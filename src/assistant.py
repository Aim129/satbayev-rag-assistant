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
    .venv\\Scripts\\python -m src.assistant langcheck   # kk-ответы до / после исправления языка (dev)
Отличие чата от экспериментов: для kk-вопросов — строгое правило языка и автоперевод (src/lang_fix.py).
Чат в браузере — src/chat_app.py.
"""
import argparse
import json
import re
import time
from bisect import bisect_right

from src.generation import REFUSAL, VARIANTS, build_messages, detect_lang, ollama_client
from src.lang_fix import RU_SHARE_MAX, ru_share, translate_messages, with_kk_rule

EMBED_MODEL = "BAAI/bge-m3"
LLM_MODEL = "qwen3:4b-instruct-2507-q4_K_M"
VARIANT = "rp11"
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
        return cls(chunks, docs, r.search, llm, TOP_K, config, index=r, kb_dir=kb_dir)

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
            lang = detect_lang(question) or "ru"  # kk узнаём по буквам ә, ғ, қ, ң, ө, ұ, ү, һ, і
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
        """Ответ LLM. Для kk: строгое правило языка, а если ответ всё равно с русскими словами —
        перевод ответа на казахский той же моделью (см. src/lang_fix.py)."""
        msgs = build_messages(question, lang, found)
        if lang != "kk" or not kk_fix:
            return self.llm(msgs).strip(), None
        answer = self.llm(with_kk_rule(msgs)).strip()
        share = ru_share(answer)
        fix = {"ru_share": round(share, 2), "translated": False}
        if share > RU_SHARE_MAX:
            tr = self.llm(translate_messages(answer)).strip()
            tr_share = ru_share(tr)
            fix["translation_ru_share"] = round(tr_share, 2)
            # перевод принимаем, только если русских слов стало меньше и ссылки [n] сохранились
            if tr and tr_share < share and cited_numbers(tr, len(found)) == cited_numbers(answer, len(found)):
                answer, fix["translated"] = tr, True
        return answer, fix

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


def langcheck(limit=None):
    """dev, только kk-вопросы, фрагменты этапа 6 (stage6_contexts_dev.json): доля ответов с русскими
    словами до (ответы rp11 из этапа 6) и после исправления чата. Test не трогаем.
    Результат: results/stage8_kk_lang_dev.json и .csv (ответы до/после — для проверки глазами)."""
    import csv

    from src.generation import CONTEXTS, RESULTS

    base_csv = RESULTS / "stage6_answers_qwen3_4b-instruct-2507-q4_K_M__rp11_dev.csv"
    with base_csv.open(encoding="utf-8-sig") as fh:
        before = {r["id"]: r for r in csv.DictReader(fh)}
    qs = [q for q in json.loads(CONTEXTS.read_text(encoding="utf-8"))["questions"] if q["lang"] == "kk"]
    qs = qs[:limit] if limit else qs
    llm, cfg = ollama_client(LLM_MODEL, VARIANTS[VARIANT]["options"])
    a = Assistant([], {}, None, llm)
    llm(build_messages("Тест", "ru", qs[0]["chunks"]))  # прогрев
    rows = []
    for i, q in enumerate(qs, 1):
        t = time.perf_counter()
        ans, fix = a.generate(q["question"], "kk", q["chunks"])
        dt = time.perf_counter() - t
        b = before[q["id"]]["answer"]
        rows.append({"id": q["id"], "question": q["question"], "answer_before": b,
                     "ru_share_before": round(ru_share(b), 2), "answer_after": ans,
                     "ru_share_after": round(ru_share(ans), 2), "translated": int(fix["translated"]),
                     "seconds_after": round(dt, 1), "seconds_before": before[q["id"]]["seconds"]})
        print(f"{i}/{len(qs)} {q['id']} {rows[-1]['ru_share_before']} → {rows[-1]['ru_share_after']}"
              f"{' (перевод)' if fix['translated'] else ''} {dt:.1f} с")
    n = len(rows)
    bad = lambda key: sum(r[key] > RU_SHARE_MAX for r in rows)  # noqa: E731
    summary = {"split": "dev", "lang": "kk", "n": n, "threshold": RU_SHARE_MAX, "llm": cfg,
               "before": {"answers_with_russian": bad("ru_share_before"),
                          "sec_per_answer": round(sum(float(r["seconds_before"]) for r in rows) / n, 1)},
               "after": {"answers_with_russian": bad("ru_share_after"),
                         "translated": sum(r["translated"] for r in rows),
                         "sec_per_answer": round(sum(r["seconds_after"] for r in rows) / n, 1)},
               "note": "до — ответы rp11 этапа 6 (те же фрагменты); после — правило KK_TAIL + автоперевод",
               "hardware": "i5-12500H / 16GB / RTX 3050 Laptop 4GB", "date": time.strftime("%Y-%m-%d %H:%M")}
    out = RESULTS / "stage8_kk_lang_dev.json"
    out.write_text(json.dumps({**summary, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    with out.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nОтветов с русскими словами (доля > {RU_SHARE_MAX}): было {summary['before']['answers_with_russian']}/{n}, "
          f"стало {summary['after']['answers_with_russian']}/{n}; переведено {summary['after']['translated']}; "
          f"время {summary['before']['sec_per_answer']} → {summary['after']['sec_per_answer']} с/ответ → {out.name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["ask", "check", "langcheck"])
    ap.add_argument("question", nargs="?")
    ap.add_argument("--lang", default="auto", choices=["auto", *LANGS])
    ap.add_argument("--limit", type=int, help="langcheck: только первые N вопросов (быстрая проверка)")
    a = ap.parse_args()
    if a.step == "check":
        return check_cpu_search()
    if a.step == "langcheck":
        return langcheck(a.limit)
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
