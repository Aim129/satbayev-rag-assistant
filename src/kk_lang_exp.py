"""Этап 8 (только чат). Казахские ответы: сравнение способов убрать русские слова и не исказить смысл.

Только dev, только kk-вопросы (30), фрагменты зафиксированы на этапе 6 (results/stage6_contexts_dev.json),
поэтому меняется только способ получить казахский ответ. Test не трогаем. Результаты этапов 6–7 не меняются.

Варианты (каждый следующий меняет одну часть):
    base        ответы rp11 этапа 6 (ничего не запускается, берутся из CSV)
    pr5         строгое правило языка (KK_TAIL) + автоперевод той же qwen3, если русских слов > 10%
    gloss       pr5 + словарь терминов ru→kk (data/glossary_ru_kk.json) в промпте и при автопереводе
    postedit    pr5 + точечная правка: русские слова, найденные словарём, qwen3 заменяет казахскими терминами;
                правка принимается, только если числа, ссылки и длина не изменились (postedit_ok)
    pivot_llm   qwen3 отвечает по-русски (её сильный язык), затем qwen3 переводит черновик на казахский
                со словарём; ссылки [n], числа и термины проверяются (check_translation)
    pivot_mt    как в чате (lang_fix.kk_answer): русский черновик qwen3 → переводчик issai/tilmash на CPU
                (по предложениям, ссылки [n] не переводятся) → проверка; при расхождении чисел/ссылок —
                запасной путь pr5 + точечная правка; оставшиеся русские термины — точечная правка
                (переводчик: 4 луча, fp32 — эталон качества)
    pivot_mt_fast  то же, но переводчик быстрее: 1 луч (greedy) + int8, 6 потоков CPU
    pivot_mt_protect  pivot_mt_fast + подготовка текста для переводчика (lang_fix.mt_prepare): тире → дефис,
                латиница и сокращения под метками (ИУП → ЖОЖ), «дисциплина» → «предмет»

Запуск (из корня проекта, Ollama запущена):
    .venv\\Scripts\\python -m src.kk_lang_exp run --variant gloss
    .venv\\Scripts\\python -m src.kk_lang_exp summary
Файлы: results/stage8_kk_lang_<вариант>_dev.json; сводка — results/stage8_kk_lang_dev.md.
"""
import argparse
import csv
import json
import time

from src.assistant import LLM_MODEL, VARIANT, cited_numbers, is_refusal
from src.generation import CONTEXTS, REFUSAL, RESULTS, VARIANTS, build_messages, ollama_client
from src import lang_fix as lf

VARIANT_NAMES = ["base", "pr5", "gloss", "postedit", "pivot_llm", "pivot_mt", "pivot_mt_fast", "pivot_mt_protect"]
DRAFTS = RESULTS / "stage8_kk_lang_ru_drafts_dev.json"   # русские черновики (общие для pivot_*)


def kk_questions():
    qs = json.loads(CONTEXTS.read_text(encoding="utf-8"))["questions"]
    return [q for q in qs if q["lang"] == "kk"]


def chunks_text(chunks):
    return "\n".join(c["text"] for c in chunks)


def gen_direct(llm, q, glossary):
    """pr5 / gloss: сразу казахский ответ; при > 10% русских слов — перевод своего ответа."""
    msgs = build_messages(q["question"], "kk", q["chunks"])
    msgs = lf.with_glossary(msgs, chunks_text(q["chunks"])) if glossary else lf.with_kk_rule(msgs)
    ans = llm(msgs).strip()
    info = {"ru_share_first": round(lf.ru_share(ans), 2), "translated": False}
    if lf.ru_share(ans) > lf.RU_SHARE_MAX:
        tm = (lf.llm_translate_messages(ans, lf.glossary_hits(ans + "\n" + chunks_text(q["chunks"])))
              if glossary else lf.translate_messages(ans))
        tr = llm(tm).strip()
        if tr and lf.ru_share(tr) < lf.ru_share(ans) and cited_numbers(tr) == cited_numbers(ans):
            ans, info["translated"] = tr, True
    return ans, info


def ru_draft(llm, q, cache):
    if q["id"] not in cache:
        cache[q["id"]] = llm(build_messages(q["question"], "ru", q["chunks"])).strip()
    return cache[q["id"]]


def pivot(draft, translate):
    """Русский черновик → казахский. Отказ не переводим, а подставляем казахскую фразу отказа."""
    if is_refusal(draft):
        return REFUSAL["kk"], {"refusal": True}
    body = draft.replace(REFUSAL["ru"], "").strip() if REFUSAL["ru"] in draft else draft
    kk = translate(body)
    if body != draft:                       # «ответ + отказ» (слабость qwen3) — фразу отказа оставляем
        kk = kk.rstrip() + " " + REFUSAL["kk"]
    return kk, {"check": lf.check_translation(body, kk)}


def run(variant, limit=None):
    qs = kk_questions()[:limit] if limit else kk_questions()
    llm, cfg = ollama_client(LLM_MODEL, VARIANTS[VARIANT]["options"])
    llm(build_messages("Тест", "ru", qs[0]["chunks"]))  # прогрев
    cache = json.loads(DRAFTS.read_text(encoding="utf-8")) if DRAFTS.exists() else {}
    mt = None
    if variant == "pivot_mt":
        mt = lf.MTTranslator(local_files_only=True, protect=False)
    elif variant == "pivot_mt_fast":
        mt = lf.MTTranslator(local_files_only=True, num_beams=1, int8=True, threads=6, protect=False)
    elif variant == "pivot_mt_protect":
        mt = lf.MTTranslator(local_files_only=True, num_beams=1, int8=True, threads=6, protect=True)
    rows = []
    for i, q in enumerate(qs, 1):
        t = time.perf_counter()
        draft = None
        if variant in ("pr5", "gloss", "postedit"):
            ans, info = gen_direct(llm, q, glossary=variant == "gloss")
            words = lf.ru_terms_left(ans)
            if variant == "postedit" and words:
                ed = llm(lf.postedit_messages(ans, words)).strip()
                info["postedit_ok"] = lf.postedit_ok(ans, ed)
                info["before_postedit"] = ans
                if info["postedit_ok"]:
                    ans = ed
        elif variant.startswith("pivot_mt"):         # ровно то, что делает чат (lang_fix.kk_answer)
            ans, info = lf.kk_answer(llm, mt, q["question"], q["chunks"])
            draft = info.pop("draft_ru", None)
        else:
            t0 = time.perf_counter()
            draft = ru_draft(llm, q, cache)
            t_draft = time.perf_counter() - t0
            if variant == "pivot_llm":
                tr = lambda ru: llm(lf.llm_translate_messages(ru, lf.glossary_hits(ru))).strip()  # noqa: E731
            else:
                tr = mt
            t1 = time.perf_counter()
            ans, info = pivot(draft, tr)
            info["translate_s"] = round(time.perf_counter() - t1, 1)
            info["draft_s"] = round(t_draft, 1)
        dt = time.perf_counter() - t
        rows.append({"id": q["id"], "type": q["type"], "question": q["question"], "gold": q["answer"],
                     "ru_draft": draft, "answer": ans, "seconds": round(dt, 1), **info,
                     **metrics(ans)})
        print(f"{i}/{len(qs)} {q['id']} ru_terms={len(rows[-1]['ru_terms'])} ru_share={rows[-1]['ru_share']}"
              f" {dt:.1f} с {info.get('check', '')}")
    DRAFTS.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    cfg_out = {"variant": variant, "split": "dev", "lang": "kk", "n": len(rows), "llm": cfg,
               "translator": f"{mt.model_id} (CPU, {mt.settings})" if mt else ("qwen3 (тот же)" if variant != "pr5" else None),
               "glossary": str(lf.GLOSSARY_PATH.name) if variant != "pr5" else None,
               "hardware": "i5-12500H / 16GB / RTX 3050 Laptop 4GB", "date": time.strftime("%Y-%m-%d %H:%M")}
    out = RESULTS / f"stage8_kk_lang_{variant}_dev.json"
    out.write_text(json.dumps({**cfg_out, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("→", out.name)


def metrics(ans):
    return {"ru_share": round(lf.ru_share(ans), 2), "ru_terms": lf.ru_terms_left(ans),
            "refusal": is_refusal(ans)}


def base_rows():
    with (RESULTS / "stage6_answers_qwen3_4b-instruct-2507-q4_K_M__rp11_dev.csv").open(encoding="utf-8-sig") as fh:
        by_id = {r["id"]: r for r in csv.DictReader(fh)}
    return [{"id": q["id"], "type": q["type"], "answer": by_id[q["id"]]["answer"],
             "seconds": float(by_id[q["id"]]["seconds"]), **metrics(by_id[q["id"]]["answer"])}
            for q in kk_questions()]


def load_rows(variant):
    if variant == "base":
        return base_rows()
    p = RESULTS / f"stage8_kk_lang_{variant}_dev.json"
    return json.loads(p.read_text(encoding="utf-8"))["rows"] if p.exists() else None


def summary():
    lines = ["| вариант | n | ответов с русскими словами (доля > 0.1) | ответов с русскими терминами | русских терминов всего | "
             "проверка перевода не пройдена | отказов | с/ответ |", "|---|---|---|---|---|---|---|---|"]
    for v in VARIANT_NAMES:
        rows = load_rows(v)
        if not rows:
            continue
        n = len(rows)
        fails = sum(bool(r.get("check")) for r in rows) if v.startswith("pivot") else "—"
        lines.append(f"| {v} | {n} | {sum(r['ru_share'] > lf.RU_SHARE_MAX for r in rows)} | "
                     f"{sum(bool(r['ru_terms']) for r in rows)} | {sum(len(r['ru_terms']) for r in rows)} | {fails} | "
                     f"{sum(r['refusal'] for r in rows)} | {sum(r['seconds'] for r in rows) / n:.1f} |")
    print("\n".join(lines))
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["run", "summary"])
    ap.add_argument("--variant", choices=VARIANT_NAMES[1:])
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    if a.step == "summary":
        return summary()
    run(a.variant, a.limit)


if __name__ == "__main__":
    main()
