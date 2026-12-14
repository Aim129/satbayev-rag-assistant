"""Этап 8. Конвейер ассистента: вопрос → поиск → ответ LLM → источники (документ и страница).

Используется ровно та конфигурация, которую выбрали на этапах 1–6 (на dev):
    фрагменты 500/100 → BGE-M3 → топ-5 по косинусу (NumPy)
    → qwen3:4b-instruct-2507-q4_K_M через Ollama, промпт SYSTEM, temperature 0,
      repeat_penalty 1.1, max 512, num_ctx 4096 (вариант rp11).

Память видеокарты (4 ГБ): эмбеддинги фрагментов считаются один раз на GPU и берутся из cache/,
после этого модель BGE-M3 переносится на CPU — вопрос из 10–20 слов кодируется на CPU быстро,
а вся видеопамять остаётся для LLM.

Команды (из корня проекта, Ollama должна быть запущена):
    .venv\\Scripts\\python -m src.assistant ask "Сколько кредитов нужно для перевода на 2 курс?"
    .venv\\Scripts\\python -m src.assistant check   # совпадает ли поиск на CPU с результатами этапа 6 (dev)
Отличие чата от экспериментов: казахские ответы (src/lang_fix.kk_answer) — qwen3 пишет по-русски,
переводчик issai/tilmash переводит, числа / ссылки / термины проверяются; замер — src/kk_lang_exp.py.
Чат в браузере — src/chat_app.py.
"""
import argparse
import json
import re
import time
from bisect import bisect_right

from src.generation import REFUSAL, VARIANTS, build_messages, ollama_client
from src.lang_fix import detect_question_lang, kk_answer

EMBED_MODEL = "BAAI/bge-m3"
LLM_MODEL = "qwen3:4b-instruct-2507-q4_K_M"
VARIANT = "rp11"
TRANSLATOR = "issai/tilmash"
CHUNK_SIZE, CHUNK_OVERLAP, TOP_K = 500, 100, 5
LANGS = ("kk", "ru", "en")


def doc_title(name):
    return name[:-4] if name.endswith(".txt") else name


def cited_numbers(answer, k=TOP_K):
    """Номера фрагментов, на которые сослалась модель: [2], [1, 3], [1][4]."""
    nums = set()
    for group in re.findall(r"\[([\d,\s]+)\]", answer):
        nums.update(int(n) for n in re.findall(r"\d+", group) if 1 <= int(n) <= k)
    return sorted(nums)


def is_refusal(answer):
    """Отказ = в ответе фраза отказа (на любом из трёх языков) и нет ни одной ссылки на фрагмент.
    Если модель дала ответ со ссылками и дописала отказ (слабость qwen3, этап 6), считаем это ответом."""
    t = answer.lower()
    has_phrase = any(p.lower().rstrip(".") in t for p in REFUSAL.values())
    return has_phrase and not cited_numbers(answer)


class Assistant:
    """search(question, k) -> [индексы фрагментов]; llm(messages) -> текст.
    Части передаются снаружи — так конвейер можно проверить на заглушках (tests/)."""

    def __init__(self, chunks, docs, search, llm, k=TOP_K, config=None, index=None, kb_dir=None):
        self.chunks, self.docs, self.search, self.llm, self.k = chunks, docs, search, llm, k
        self.config = config or {}
        # для админ-панели: index — объект с emb, chunks, encode_passages(), save_cache() (DenseRetriever)
        self.index, self.kb_dir, self._last_cache = index, kb_dir, None
        self.translator = None   # переводчик ru→kk для казахских ответов (load_translator)

    @classmethod
    def load(cls, llm_model=LLM_MODEL, embed_device="cpu", kb_dir=None):
        """Настоящая конфигурация: BGE-M3 + Ollama. kb_dir — папка документов
        (чат: kb/, см. src/knowledge_base.py; по умолчанию docs/ — как в экспериментах)."""
        import torch

        from src.chunking import ROOT, chunk_fixed, load_docs
        from src.retrievers import DenseRetriever

        kb_dir = kb_dir or ROOT / "docs"
        docs = load_docs(kb_dir)
        chunks = chunk_fixed(docs, CHUNK_SIZE, CHUNK_OVERLAP)
        gpu = torch.cuda.is_available()
        # эмбеддинги фрагментов: из cache/ или (первый запуск) считаются на GPU в fp16, как на этапе 3
        r = DenseRetriever(EMBED_MODEL, chunks, device="cuda" if gpu else "cpu", fp16=True, batch_size=8)
        if gpu and embed_device == "cpu":
            r.model.to("cpu").float()       # вопрос кодируем на CPU — видеопамять остаётся для LLM
            torch.cuda.empty_cache()
        llm, llm_cfg = ollama_client(llm_model, VARIANTS[VARIANT]["options"])
        config = {"chunks": f"fixed {CHUNK_SIZE}/{CHUNK_OVERLAP}", "n_chunks": len(chunks),
                  "embedding": f"{EMBED_MODEL} (запрос на {embed_device if gpu else 'cpu'})",
                  "top_k": TOP_K, "llm": llm_model, "variant": VARIANT, "llm_options": llm_cfg["options"],
                  "kb": kb_dir.name}
        a = cls(chunks, docs, r.search, llm, TOP_K, config, index=r, kb_dir=kb_dir)
        a.load_translator()
        return a

    def load_translator(self, model_id=TRANSLATOR):
        """Переводчик ru→kk (issai/tilmash, NLLB 1.3B) на CPU, если модель уже скачана в кэш HF.
        Нет модели — казахские ответы идут запасным путём (lang_fix.direct_kk), чат работает."""
        from src.lang_fix import MTTranslator
        try:
            # выбранный на dev вариант pivot_mt_protect: жадный перевод, int8, 6 потоков, защита терминов
            self.translator = MTTranslator(model_id, local_files_only=True, num_beams=1, int8=True,
                                           threads=6, protect=True)
        except Exception as e:  # noqa: BLE001
            print(f"Переводчик {model_id} не загружен ({type(e).__name__}): kk-ответы без него")
            self.translator = None
        self.config["kk_translator"] = self.translator.model_id + " (CPU)" if self.translator else None

    def reindex(self):
        """После изменения kb/: заново режем документы на фрагменты, но эмбеддинги считаем только
        для новых фрагментов — у неизменённых документов фрагменты те же и берутся из старого индекса.
        Результат: тот же индекс, что дал бы полный пересчёт с нуля."""
        import numpy as np

        from src.chunking import chunk_fixed, load_docs

        t = time.perf_counter()
        idx = self.index
        docs = load_docs(self.kb_dir)
        chunks = chunk_fixed(docs, CHUNK_SIZE, CHUNK_OVERLAP)
        key = lambda c: (c["doc"], c["start"], c["end"], c["text"])  # noqa: E731
        old = {key(c): i for i, c in enumerate(idx.chunks)}
        rows = [old.get(key(c)) for c in chunks]
        keep = [j for j, r in enumerate(rows) if r is not None]
        new = [j for j, r in enumerate(rows) if r is None]
        emb = np.empty((len(chunks), idx.emb.shape[1]), dtype=np.float32)
        emb[keep] = idx.emb[[rows[j] for j in keep]]
        if new:
            emb[new] = idx.encode_passages([chunks[j]["text"] for j in new])
        idx.emb, idx.chunks = emb, chunks
        self.docs, self.chunks = docs, chunks
        self.config["n_chunks"] = len(chunks)
        # кэш, чтобы следующий запуск не пересчитывал; предыдущий кэш этой сессии больше не нужен
        path = idx.save_cache()
        if self._last_cache and self._last_cache != path:
            for p in (self._last_cache, self._last_cache.with_suffix(".json")):
                p.unlink(missing_ok=True)
        self._last_cache = path
        return {"docs": len(docs), "chunks": len(chunks), "encoded": len(new),
                "removed": len(idx_old_unused(rows, len(old))), "seconds": round(time.perf_counter() - t, 1)}

    def doc_chunks(self):
        """Сколько фрагментов у каждого документа — для админ-панели."""
        n = {}
        for c in self.chunks:
            n[c["doc"]] = n.get(c["doc"], 0) + 1
        return n

    def warmup(self):
        """Первый вызов загружает LLM в память (~несколько секунд)."""
        self.llm(build_messages("Тест", "ru", [self.chunks[0]]))

    def pages_of(self, chunk):
        """Фрагмент может начинаться на одной странице и заканчиваться на следующей."""
        starts = self.docs[chunk["doc"]]["page_starts"]
        return chunk["page"], bisect_right(starts, max(chunk["start"], chunk["end"] - 1))

    def ask(self, question, lang="auto"):
        question = question.strip()
        if lang not in LANGS:
            # kk — по буквам ә, ғ, қ, ң, ө, ұ, ү, һ, і или по частым казахским словам без них («калай»)
            lang = detect_question_lang(question) or "ru"
        t0 = time.perf_counter()
        top = self.search(question, self.k)
        t1 = time.perf_counter()
        found = [self.chunks[ci] for ci in top]
        answer, fix = self.generate(question, lang, found)
        t2 = time.perf_counter()

        cited = cited_numbers(answer, len(found))
        refusal = is_refusal(answer)
        sources = []
        for n, c in enumerate(found, 1):
            p1, p2 = self.pages_of(c)
            sources.append({"n": n, "doc": c["doc"], "title": doc_title(c["doc"]),
                            "page": p1, "page_end": p2, "start": c["start"], "end": c["end"],
                            "text": c["text"], "cited": n in cited})
        return {"question": question, "lang": lang, "answer": answer, "refusal": refusal,
                "cited": cited, "sources": sources, "lang_fix": fix,
                "search_ms": round((t1 - t0) * 1000), "llm_s": round(t2 - t1, 1)}

    def generate(self, question, lang, found, kk_fix=True):
        """Ответ LLM. Для kk — src/lang_fix.kk_answer: с переводчиком qwen3 пишет по-русски, переводчик
        переводит, числа/ссылки/термины проверяются; без переводчика — правило языка, автоперевод,
        точечная замена терминов по словарю."""
        if lang != "kk" or not kk_fix:
            return self.llm(build_messages(question, lang, found)).strip(), None
        return kk_answer(self.llm, self.translator, question, found, self.k)

    def page_text(self, doc, page, start=None, end=None):
        """Текст страницы (нормализованный, как его видел поиск) — для кнопки «Открыть страницу».
        start/end — смещения фрагмента в документе: возвращаем, какую часть страницы подсветить."""
        d = self.docs.get(doc)  # только документы из docs/ — произвольный путь не откроется
        if d is None or not 1 <= page <= len(d["page_starts"]):
            return None
        starts, text = d["page_starts"], d["text"]
        ps = starts[page - 1]
        pe = starts[page] - 1 if page < len(starts) else len(text)
        mark = None
        if start is not None and end is not None and start < pe and end > ps:
            mark = [max(start, ps) - ps, min(end, pe) - ps]
        return {"doc": doc, "title": doc_title(doc), "page": page, "pages": len(starts),
                "text": text[ps:pe], "mark": mark}


def idx_old_unused(rows, n_old):
    """Номера старых фрагментов, которых нет в новом индексе (удалённые или изменённые)."""
    used = {r for r in rows if r is not None}
    return [i for i in range(n_old) if i not in used]


def check_cpu_search():
    """Сравнивает топ-5 поиска (запрос на CPU) с сохранёнными фрагментами этапа 6
    (results/stage6_contexts_dev.json, запрос на GPU fp16). Только dev, test не трогаем."""
    from src.generation import CONTEXTS

    a = Assistant.load()
    data = json.loads(CONTEXTS.read_text(encoding="utf-8"))["questions"]
    same, diffs = 0, []
    for q in data:
        top = [(a.chunks[ci]["doc"], a.chunks[ci]["text"]) for ci in a.search(q["question"], TOP_K)]
        ref = [(c["doc"], c["text"]) for c in q["chunks"]]
        if top == ref:
            same += 1
        else:
            diffs.append((q["id"], len(set(top) & set(ref))))
    print(f"Топ-5 совпадает полностью (с порядком): {same}/{len(data)}")
    for qid, common in diffs[:10]:
        print(f"  {qid}: общих фрагментов {common}/5")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["ask", "check"])
    ap.add_argument("question", nargs="?")
    ap.add_argument("--lang", default="auto", choices=["auto", *LANGS])
    a = ap.parse_args()
    if a.step == "check":
        return check_cpu_search()
    if not a.question:
        raise SystemExit('Укажите вопрос: python -m src.assistant ask "..."')
    r = Assistant.load().ask(a.question, a.lang)
    print(f"\n[{r['lang']}] {r['answer']}\n")
    for s in r["sources"]:
        pages = s["page"] if s["page"] == s["page_end"] else f"{s['page']}–{s['page_end']}"
        print(f"{'*' if s['cited'] else ' '} [{s['n']}] {s['title']}, стр. {pages}")
    print(f"\nпоиск {r['search_ms']} мс, ответ {r['llm_s']} с (* — модель сослалась на фрагмент)")


if __name__ == "__main__":
    main()
