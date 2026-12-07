"""Этап 7. Ablation — только dev. Из готовой системы убирается ОДНА часть, остальное как в финале
(500/100 → BGE-M3 fp16 → топ-5 → qwen3:4b-instruct, промпт SYSTEM, repeat_penalty 1.1).

Что убираем                     | как                                              | чем мерим
--------------------------------|--------------------------------------------------|-----------------------------
перекрытие фрагментов           | 500/0 вместо 500/100                              | поиск: R@5, MRR (авто)
BGE-M3 (сильные эмбеддинги)     | multilingual-e5-base вместо BGE-M3                | поиск (= этап 1) + ответы LLM
поиск целиком (RAG)             | LLM без фрагментов, промпт SYSTEM_NORAG           | ответы LLM
правило отказа в промпте        | SYSTEM без пункта 3 (SYSTEM_NOREFUSAL)            | ответы LLM
repeat_penalty                  | уже есть: база этапа 6б (оценена вместе с rp11)   | ответы LLM

Шаг 1 (GPU, без Ollama):   .venv\\Scripts\\python -m src.run_ablation retrieval
    → results/stage7_ablation_overlap0_dev.json
    → results/stage7_ablation_contexts_e5_dev.json (топ-5 e5-base для генерации)
Шаг 2 (Ollama):            .venv\\Scripts\\python -m src.run_ablation answers [norag norefusal e5]
    → results/stage7_ablation_answers_<имя>_dev.csv/.json
Шаг 3 (после оценки 0/1):  .venv\\Scripts\\python -m src.run_ablation summary
    → results/stage7_ablation_dev.md
"""
import argparse
import gc
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
LLM = "ollama:qwen3:4b-instruct-2507-q4_K_M"
FINAL_CONTEXTS = RESULTS / "stage6_contexts_dev.json"
E5_CONTEXTS = RESULTS / "stage7_ablation_contexts_e5_dev.json"
FINAL_ANSWERS = RESULTS / "stage6_answers_qwen3_4b-instruct-2507-q4_K_M__rp11_dev.csv"
NO_RP_ANSWERS = RESULTS / "stage6_answers_qwen3_4b-instruct-2507-q4_K_M_dev.csv"

# имя → (фрагменты, вариант generation.VARIANTS, что убрано)
GEN_ABLATIONS = {
    "norag": (FINAL_CONTEXTS, "rp11_norag", "без поиска: LLM отвечает без фрагментов"),
    "norefusal": (FINAL_CONTEXTS, "rp11_norefusal", "без правила отказа в промпте"),
    "e5": (E5_CONTEXTS, "rp11", "e5-base вместо BGE-M3"),
}
RETR_FINAL = RESULTS / "stage3_bge_m3_dev.json"
RETR_ABLATIONS = {
    "без перекрытия (500/0)": RESULTS / "stage7_ablation_overlap0_dev.json",
    "e5-base вместо BGE-M3": RESULTS / "stage1_baseline_dev.json",
}


def answers_path(name):
    return RESULTS / f"stage7_ablation_answers_{name}_dev.csv"


def retrieval():
    import torch

    from src.chunking import chunk_fixed, load_docs
    from src.evaluate import evaluate, print_errors, print_metrics
    from src.generation import make_contexts
    from src.retrievers import DenseRetriever

    docs = load_docs()
    chunks = chunk_fixed(docs, 500, 0)
    r = DenseRetriever("BAAI/bge-m3", chunks, fp16=True, batch_size=8)
    r.search("query warmup", 5)
    cfg = {"chunking": "fixed", "size": 500, "overlap": 0, "model": "BAAI/bge-m3", "fp16": True,
           "search": "dense", "k": 5, "device": r.device, "index_seconds": round(r.index_seconds, 1),
           "ablation": "без перекрытия фрагментов"}
    out = evaluate(r.search, chunks, docs, "stage7_ablation_overlap0", cfg, split="dev")
    print_metrics(out)
    print_errors(out, n=5)
    del r
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    # фрагменты e5-base (500/100) для ablation генерации; эмбеддинги e5 уже в cache/ с этапа 1
    make_contexts(split="dev", model="intfloat/multilingual-e5-base", path=E5_CONTEXTS)


def answers(names):
    from src.generation import run
    for name in names:
        ctx, variant, _ = GEN_ABLATIONS[name]
        if not ctx.exists():
            raise SystemExit(f"Нет {ctx.name} — сначала: python -m src.run_ablation retrieval")
        run(LLM, variant=variant, contexts=ctx, path=answers_path(name))


def summary():
    from src.summarize_llm import pct

    out = ["# Этап 7. Ablation (dev): убираем из готовой системы по одной части", "",
           "## Поиск (answerable, 89 вопросов; шум ≈ ±0.05)", "",
           "| вариант | R@5 all | kk | ru | en | cross | MRR@5 | docR@5 | мс/запрос |",
           "|---|---|---|---|---|---|---|---|---|"]
    for name, p in [("**готовая система** (500/100, BGE-M3)", RETR_FINAL), *RETR_ABLATIONS.items()]:
        if not p.exists():
            out.append(f"| {name} | (нет {p.name}) |||||||| ")
            continue
        m = json.loads(p.read_text(encoding="utf-8"))["metrics"]
        out.append(f"| {name} | {m['all']['recall@5']} | {m['kk']['recall@5']} | {m['ru']['recall@5']} | "
                   f"{m['en']['recall@5']} | {m['cross']['recall@5']} | {m['all']['mrr@5']} | "
                   f"{m['all']['doc_recall@5']} | {m['ms_per_query']} |")

    out += ["", "## Ответы LLM (оценка 0/1, все 104 вопроса dev)", "",
            "correct no_answer — доля верных отказов на 15 вопросах dev без ответа в документах. "
            "Строка «без repeat_penalty» — оценка этапа 6 (в summary.md есть и повторная оценка 6б).", "",
            "| вариант | с/ответ | faithful | correct | correct kk / ru / en | correct no_answer | refusal_ok | lang_ok | оценено |",
            "|---|---|---|---|---|---|---|---|---|"]
    rows = [("**готовая система** (rp11)", FINAL_ANSWERS),
            ("без repeat_penalty (база, оценка этапа 6)", NO_RP_ANSWERS),
            *[(desc, answers_path(n)) for n, (_, _, desc) in GEN_ABLATIONS.items()]]
    for name, p in rows:
        if not p.exists():
            out.append(f"| {name} | (нет {p.name}) ||||||||")
            continue
        df = pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig")

        def mean(part, col):
            v = pd.to_numeric(part[col], errors="coerce").dropna()
            return pct(v.mean()) if len(v) else "—"
        langs = " / ".join(mean(df[df.lang == lg], "correct") for lg in ("kk", "ru", "en"))
        n_done = int((pd.to_numeric(df.correct, errors="coerce").notna()).sum())
        out.append(f"| {name} | {pd.to_numeric(df.seconds).mean():.1f} | {mean(df, 'faithful')} | "
                   f"{mean(df, 'correct')} | {langs} | {mean(df[df.type == 'no_answer'], 'correct')} | "
                   f"{mean(df, 'refusal_ok')} | {mean(df, 'lang_ok')} | {n_done} из {len(df)} |")
    path = RESULTS / "stage7_ablation_dev.md"
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["retrieval", "answers", "summary"])
    ap.add_argument("names", nargs="*", help=f"для answers: {' '.join(GEN_ABLATIONS)} (по умолчанию все)")
    a = ap.parse_args()
    if a.step == "retrieval":
        retrieval()
    elif a.step == "answers":
        answers(a.names or list(GEN_ABLATIONS))
    else:
        summary()


if __name__ == "__main__":
    main()
