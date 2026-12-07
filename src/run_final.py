"""Этап 7. Финальный прогон на test — ОДИН раз, итоговая конфигурация этапов 1–6б:
фрагменты 500/100 → BAAI/bge-m3 (fp16) → топ-5 по косинусу → qwen3:4b-instruct-2507-q4_K_M,
промпт SYSTEM, temperature 0, repeat_penalty 1.1, max 512, num_ctx 4096 (вариант rp11).

Шаг 1 (GPU, BGE-M3; Ollama можно не запускать):
    .venv\\Scripts\\python -m src.run_final retrieval
    → results/stage7_final_retrieval_test.json — Recall@5, MRR, docR@5 по kk/ru/en/cross, время
    → results/stage7_contexts_test.json        — топ-5 фрагментов для всех 52 вопросов test
Шаг 2 (Ollama, модель целиком в GPU — BGE-M3 к этому моменту выгружен):
    .venv\\Scripts\\python -m src.run_final answers
    → results/stage7_answers_qwen3_rp11_test.csv/.json — ответы + пустые колонки оценки 0/1
Шаг 3 (после оценки faithful / correct / lang_ok / refusal_ok):
    .venv\\Scripts\\python -m src.run_final summary
    → results/stage7_final_test.md — поиск и генерация на test рядом с dev

Test запускается один раз: если результат шага уже есть, шаг не выполняется.
--force — только если прогон упал на середине (тогда записать это в summary.md).
Ничего на test не настраивается: все параметры взяты из выбора на dev.
"""
import argparse
import gc
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RETRIEVAL = RESULTS / "stage7_final_retrieval_test.json"
CONTEXTS = RESULTS / "stage7_contexts_test.json"
ANSWERS = RESULTS / "stage7_answers_qwen3_rp11_test.csv"
REPORT = RESULTS / "stage7_final_test.md"
LLM = "ollama:qwen3:4b-instruct-2507-q4_K_M"
VARIANT = "rp11"
CONFIG = {"chunking": "fixed", "size": 500, "overlap": 100, "model": "BAAI/bge-m3", "fp16": True,
          "batch_size": 8, "search": "dense", "k": 5,
          "llm": LLM, "llm_variant": VARIANT, "prompt": "SYSTEM"}
# для сравнения в отчёте: те же этапы на dev
DEV_RETRIEVAL = RESULTS / "stage3_bge_m3_dev.json"
DEV_ANSWERS = RESULTS / "stage6_answers_qwen3_4b-instruct-2507-q4_K_M__rp11_dev.csv"
MANUAL = ["faithful", "correct", "lang_ok", "refusal_ok"]


def guard(path, force):
    if path.exists() and not force:
        raise SystemExit(f"{path.name} уже есть — test запускается один раз. "
                         "Повтор только если прогон упал (--force), и это нужно отметить в summary.md.")


def retrieval(force=False):
    guard(RETRIEVAL, force)
    import torch

    from src.chunking import chunk_fixed, load_docs
    from src.evaluate import evaluate, print_errors, print_metrics
    from src.generation import make_contexts
    from src.retrievers import DenseRetriever

    docs = load_docs()
    chunks = chunk_fixed(docs, CONFIG["size"], CONFIG["overlap"])
    r = DenseRetriever(CONFIG["model"], chunks, fp16=True, batch_size=CONFIG["batch_size"])
    r.search("query warmup", 5)
    cfg = {**CONFIG, "device": r.device, "index_seconds": round(r.index_seconds, 1)}
    out = evaluate(r.search, chunks, docs, "stage7_final_retrieval", cfg, split="test")
    print_metrics(out)
    print_errors(out, n=5)
    del r
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    # фрагменты для генерации — тот же поиск (эмбеддинги фрагментов уже в cache/), все 52 вопроса
    make_contexts(split="test", path=CONTEXTS)


def answers(force=False):
    guard(ANSWERS, force)
    if not CONTEXTS.exists():
        raise SystemExit("Сначала шаг 1: python -m src.run_final retrieval")
    from src.generation import run
    run(LLM, variant=VARIANT, contexts=CONTEXTS, path=ANSWERS)


def llm_table(df):
    from src.summarize_llm import manual_block
    return manual_block(df)


def summary():
    test = json.loads(RETRIEVAL.read_text(encoding="utf-8"))
    dev = json.loads(DEV_RETRIEVAL.read_text(encoding="utf-8"))
    out = ["# Этап 7. Финальный прогон на test", "",
           f"Конфигурация: {json.dumps(CONFIG, ensure_ascii=False)}", "",
           f"Дата прогона поиска: {test['date']}. Оборудование: {test['hardware']['machine']}.", "",
           "## Поиск (только answerable)", "",
           "| split | n | R@5 all | kk | ru | en | cross | mono | MRR@5 | docR@5 | мс/запрос |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, o in (("dev", dev), ("**test**", test)):
        m = o["metrics"]
        out.append(f"| {name} | {m['all']['n']} | {m['all']['recall@5']} | {m['kk']['recall@5']} | "
                   f"{m['ru']['recall@5']} | {m['en']['recall@5']} | {m['cross']['recall@5']} | "
                   f"{m['mono']['recall@5']} | {m['all']['mrr@5']} | {m['all']['doc_recall@5']} | "
                   f"{m['ms_per_query']} |")
    out += ["", f"На test {test['metrics']['all']['n']} вопросов answerable: один вопрос = "
            f"{1 / test['metrics']['all']['n']:.3f}, шум примерно ±0.07.", ""]

    if ANSWERS.exists():
        meta = json.loads(ANSWERS.with_suffix(".json").read_text(encoding="utf-8"))
        tdf = pd.read_csv(ANSWERS, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        ddf = pd.read_csv(DEV_ANSWERS, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        loops = int((pd.to_numeric(tdf.answer.str.len()) > 1500).sum())
        out += ["## Генерация (оценка 0/1)", "",
                f"Время: {meta['sec_per_answer']} с/ответ на test. Очень длинных ответов (> 1500 симв., "
                f"признак зацикливания): {loops}.", "", "### test", ""] + llm_table(tdf)
        out += ["", "### dev (для сравнения, этап 6б)", ""] + llm_table(ddf)
        miss = [m for m in MANUAL if (tdf[m] == "").any()]
        if miss:
            out += ["", f"Внимание: не все ответы test оценены ({', '.join(miss)})."]
    REPORT.write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["retrieval", "answers", "summary"])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.step == "retrieval":
        retrieval(a.force)
    elif a.step == "answers":
        answers(a.force)
    else:
        summary()


if __name__ == "__main__":
    main()
