"""Этап 8 (только чат). Неаккуратные казахские вопросы: без казахских букв и со смесью русских слов.

Повод (09.12): в чате вопрос «академический демалыс калай алады» получил отказ, хотя поиск нашёл
верные фрагменты (5 из 5 про академический отпуск). Причины: язык определился как ru (нет букв ә, қ, ұ…),
а qwen3 на русском черновике ответила «информация не найдена».

Только dev, только kk-вопросы (30: 25 answerable + 5 no_answer). Новые вопросы не придумываются:
неаккуратные версии получаются из настоящих вопросов dev по правилам:
    clean   вопрос как есть
    plain   казахские буквы → похожие русские (ә→а, қ→к, ұ→у, і→и…), как на русской раскладке
    mix     plain + один казахский термин заменён русским словом из словаря data/glossary_ru_kk.json
            (первое слово русского термина вместо слова, начинающегося с казахского термина:
            «Академиялық демалысты қалай…» → «академический отпуск калай…»). Вопросы без термина из словаря
            в mix не входят; 2 версии, где замена изменила смысл (MIX_BAD, проверено глазами), — тоже.

Шаги (из корня проекта):
    .venv\\Scripts\\python -m src.kk_noisy_exp langdetect   # определение языка: старое и новое (без моделей)
    .venv\\Scripts\\python -m src.kk_noisy_exp contexts     # поиск BGE-M3 (GPU) для всех версий → JSON
    .venv\\Scripts\\python -m src.kk_noisy_exp run          # ответы как в чате (Ollama + issai/tilmash)
    .venv\\Scripts\\python -m src.kk_noisy_exp summary      # таблица → results/stage8_kk_noisy_dev.md
Поиск и генерация — итоговая конфигурация (500/100, BGE-M3, топ-5; qwen3 rp11; kk — lang_fix.kk_answer).
Сравнение «до / после» повторной попытки делается в одном прогоне: при temperature 0 ответ без повтора —
это ответ до шага retry (отказ), поэтому отдельный прогон не нужен.
"""
import argparse
import json
import re
import time

from src import lang_fix as lf
from src.evaluate import RESULTS, load_questions

CONTEXTS = RESULTS / "stage8_kk_noisy_contexts_dev.json"
ANSWERS = RESULTS / "stage8_kk_noisy_answers_dev.json"
REPORT = RESULTS / "stage8_kk_noisy_dev.md"
VERSIONS = ("clean", "plain", "mix")


def term_regex(kk):
    """Казахский термин словаря в написании без казахских букв; у каждого слова допускаем окончание
    (основа — слово без двух последних букв, не короче 4): «академиялық демалыс» ловит «академиялык демалысты»."""
    words = [lf.to_plain(w.lower()) for w in re.findall(r"[^\s/()]+", kk.split("/")[0])]
    stems = [w[:max(4, len(w) - 2)] for w in words]
    return re.compile(r"\b" + r"\s+".join(re.escape(s) + r"\w*" for s in stems), flags=re.I)


# версии mix, где замена изменила смысл вопроса (проверено глазами 09.12) — в замер не входят
MIX_BAD = {"q089": "«сабаққа қатыспауға» → «посещение»: пропало «не посещать»",
           "q164": "«доллар бағамы» (курс) → «доллар оценка»"}


def mix(question):
    """plain + один термин словаря: казахский термин → русский (как в словаре, без скобок).
    Сначала самые длинные термины: «академиялық демалыс» раньше, чем «демалыс»."""
    q = lf.to_plain(question)
    terms = sorted(lf.glossary(), key=lambda t: -len(t["kk"].split()))
    for t in terms:
        if len(t["kk"].split()[0]) < 4:
            continue
        m = term_regex(t["kk"]).search(q)
        if m:
            ru = re.sub(r"\s*\(.*?\)", "", t["ru"].split("/")[0]).strip()
            return q[:m.start()] + ru + q[m.end():], t["ru"]
    return None, None


def versions(q, qid=None):
    out = {"clean": q, "plain": lf.to_plain(q)}
    m, term = mix(q)
    if m and qid not in MIX_BAD:
        out["mix"] = m
    return out, term


def kk_dev():
    df = load_questions("dev")
    return df[df.lang == "kk"]


def langdetect():
    """Доля верно определённых языков: старое правило (generation.detect_lang) и новое (lf.detect_question_lang).
    Проверяем и ложные срабатывания: ru- и en-вопросы dev не должны стать kk."""
    from src.generation import detect_lang
    df = load_questions("dev")
    lines = ["| вопросы | n | старое правило | новое правило |", "|---|---|---|---|"]
    rows = []
    for lang in ("ru", "en"):
        qs = list(df[df.lang == lang].question)
        rows.append((f"{lang}, как есть", qs, lang))
    kk = kk_dev()
    vs = [versions(q, i)[0] for i, q in zip(kk.id, kk.question)]
    for v in VERSIONS:
        rows.append((f"kk, {v}", [x[v] for x in vs if v in x], "kk"))
    errors = []
    for name, qs, gold in rows:
        old = sum(detect_lang(q) == gold for q in qs)
        new = sum(lf.detect_question_lang(q) == gold for q in qs)
        errors += [(name, q, lf.detect_question_lang(q)) for q in qs if lf.detect_question_lang(q) != gold]
        lines.append(f"| {name} | {len(qs)} | {old}/{len(qs)} | {new}/{len(qs)} |")
    lines.append(f"| пример из чата | 1 | {detect_lang('академический демалыс калай алады')} | "
                 f"{lf.detect_question_lang('академический демалыс калай алады')} |")
    print("\n".join(lines))
    for e in errors:
        print("  ошибка нового правила:", e)
    return lines, errors


def contexts():
    from src.chunking import chunk_fixed, load_docs
    from src.evaluate import is_relevant, quote_spans
    from src.retrievers import DenseRetriever
    docs = load_docs()
    chunks = chunk_fixed(docs, 500, 100)
    r = DenseRetriever("BAAI/bge-m3", chunks, fp16=True, batch_size=8)
    out = []
    for q in kk_dev().itertuples():
        vs, term = versions(q.question, q.id)
        spans = quote_spans(docs, q.document, q.evidence) if q.type == "answerable" else []
        item = {"id": q.id, "type": q.type, "answer": q.answer, "document": q.document, "mix_term": term,
                "versions": {}}
        for v, text in vs.items():
            top = r.search(text, 5)
            rank = next((i + 1 for i, ci in enumerate(top) if is_relevant(chunks[ci], q.document, spans)), 0)
            doc_hit = any(chunks[ci]["doc"] == q.document for ci in top)
            item["versions"][v] = {"question": text, "retrieval_rank": rank, "doc_hit": doc_hit,
                                   "chunks": [{k: chunks[ci][k] for k in ("doc", "page", "text")} for ci in top]}
        out.append(item)
        print(q.id, {v: x["retrieval_rank"] for v, x in item["versions"].items()})
    CONTEXTS.write_text(json.dumps({"retrieval": "fixed 500/100, BAAI/bge-m3 fp16, dense top-5", "split": "dev",
                                    "questions": out}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("→", CONTEXTS.name)


def run(limit=None):
    from src.assistant import LLM_MODEL, VARIANT, TRANSLATOR, is_refusal
    from src.generation import VARIANTS, build_messages, ollama_client
    qs = json.loads(CONTEXTS.read_text(encoding="utf-8"))["questions"][:limit]
    llm, cfg = ollama_client(LLM_MODEL, VARIANTS[VARIANT]["options"])
    llm(build_messages("Тест", "ru", qs[0]["versions"]["clean"]["chunks"]))  # прогрев
    mt = lf.MTTranslator(TRANSLATOR, local_files_only=True, num_beams=1, int8=True, threads=6, protect=True)
    rows = []
    for q in qs:
        for v, x in q["versions"].items():
            t = time.perf_counter()
            ans, info = lf.kk_answer(llm, mt, x["question"], x["chunks"], retry=True)
            retry = info.get("retry")
            rows.append({"id": q["id"], "type": q["type"], "version": v, "question": x["question"],
                         "gold": q["answer"], "retrieval_rank": x["retrieval_rank"], "doc_hit": x["doc_hit"],
                         "refusal_before": bool(retry) or is_refusal(ans),   # без retry: отказ, если был повтор
                         "refusal_after": is_refusal(ans), "retry": retry, "answer": ans,
                         "draft_ru": info.get("draft_ru"), "mode": info.get("mode"),
                         "seconds": round(time.perf_counter() - t, 1)})
            print(q["id"], v, "отказ до/после:", rows[-1]["refusal_before"], rows[-1]["refusal_after"],
                  f"{rows[-1]['seconds']} с", ("→ " + retry["question"]) if retry else "")
    ANSWERS.write_text(json.dumps({"llm": cfg, "translator": f"{TRANSLATOR} (CPU, {mt.settings})",
                                   "retry": "lf.rewrite_question → ответ на тех же фрагментах",
                                   "hardware": "i5-12500H / 16GB / RTX 3050 Laptop 4GB",
                                   "date": time.strftime("%Y-%m-%d %H:%M"), "rows": rows},
                                  ensure_ascii=False, indent=1), encoding="utf-8")
    print("→", ANSWERS.name)


def summary():
    rows = json.loads(ANSWERS.read_text(encoding="utf-8"))["rows"]
    lines = ["| версия | n (ans / no) | поиск: R@5 / docR@5 | отказы на answerable: до → после | "
             "отказы на no_answer: до → после | повторов | с/ответ |", "|---|---|---|---|---|---|---|"]
    for v in VERSIONS:
        rs = [r for r in rows if r["version"] == v]
        a = [r for r in rs if r["type"] == "answerable"]
        n = [r for r in rs if r["type"] == "no_answer"]
        if not rs:
            continue
        lines.append(f"| {v} | {len(a)} / {len(n)} | {sum(r['retrieval_rank'] > 0 for r in a)}/{len(a)} / "
                     f"{sum(r['doc_hit'] for r in a)}/{len(a)} | "
                     f"{sum(r['refusal_before'] for r in a)} → {sum(r['refusal_after'] for r in a)} | "
                     f"{sum(r['refusal_before'] for r in n)} → {sum(r['refusal_after'] for r in n)} | "
                     f"{sum(bool(r['retry']) for r in rs)} | {sum(r['seconds'] for r in rs) / len(rs):.1f} |")
    print("\n".join(lines))
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["langdetect", "contexts", "run", "summary"])
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    {"langdetect": langdetect, "contexts": contexts, "summary": summary}.get(a.step, lambda: run(a.limit))()


if __name__ == "__main__":
    main()
