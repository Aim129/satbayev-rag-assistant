"""Этап 1. Baseline: фрагменты 500/100, intfloat/multilingual-e5-base (query:/passage:), топ-5.

Запуск:  .venv\\Scripts\\python -m src.run_baseline [--split dev]
"""
import argparse

from src.chunking import chunk_fixed, load_docs
from src.evaluate import evaluate, print_errors, print_metrics
from src.retrievers import DenseRetriever

CONFIG = {"chunking": "fixed", "size": 500, "overlap": 100,
          "model": "intfloat/multilingual-e5-base", "search": "dense", "k": 5}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    a = ap.parse_args()

    docs = load_docs()
    chunks = chunk_fixed(docs, CONFIG["size"], CONFIG["overlap"])
    r = DenseRetriever(CONFIG["model"], chunks)
    cfg = {**CONFIG, "device": r.device, "index_seconds": round(r.index_seconds, 1)}
    r.search("query warmup", 5)  # прогрев, чтобы первый запрос не искажал время
    out = evaluate(r.search, chunks, docs, "stage1_baseline", cfg, split=a.split)
    print_metrics(out)
    print(f"индексация: {cfg['index_seconds']} с на {cfg['device']}")
    print_errors(out)


if __name__ == "__main__":
    main()
