"""Этап 2. Разбиение: 300 / 500 / 800 символов (перекрытие 20%) и по пунктам документа.
Всё остальное как в baseline: multilingual-e5-base, dense, топ-5, только dev.

Запуск:  .venv\\Scripts\\python -m src.run_chunking
"""
import gc

import torch

from src.chunking import CHUNKERS, load_docs
from src.evaluate import (evaluate, is_relevant, load_questions, print_errors,
                          print_metrics, quote_spans)
from src.retrievers import DenseRetriever

MODEL = "intfloat/multilingual-e5-base"
VARIANTS = [
    ("stage2_fixed300", "fixed", 300, 60),
    ("stage1_baseline", "fixed", 500, 100),   # baseline (из кэша эмбеддингов)
    ("stage2_fixed800", "fixed", 800, 160),
    ("stage2_sections500", "sections", 500, 100),
]


def recall_ceiling(chunks, docs, split="dev"):
    """Доля вопросов, для которых ХОТЬ ОДИН фрагмент покрывает >= 80% цитаты (потолок Recall)."""
    q = load_questions(split)
    q = q[q.type == "answerable"]
    ok = sum(any(is_relevant(c, r.document, quote_spans(docs, r.document, r.evidence)) for c in chunks)
             for r in q.itertuples())
    return round(ok / len(q), 3)


def main():
    docs = load_docs()
    outs = []
    for name, method, size, overlap in VARIANTS:
        chunks = CHUNKERS[method](docs, size, overlap)
        ceiling = recall_ceiling(chunks, docs)
        r = DenseRetriever(MODEL, chunks)
        r.search("query warmup", 5)
        cfg = {"chunking": method, "size": size, "overlap": overlap, "model": MODEL,
               "search": "dense", "k": 5, "device": r.device,
               "index_seconds": round(r.index_seconds, 1), "recall_ceiling_dev": ceiling}
        out = evaluate(r.search, chunks, docs, name, cfg, split="dev")
        print_metrics(out)
        print_errors(out, n=3)
        outs.append(out)
        del r
        gc.collect()
        torch.cuda.empty_cache()

    print("\n\nИТОГ (dev)")
    print(f"{'вариант':<22}{'фрагм':>6}{'потолок':>8}{'R@5':>7}{'kk':>7}{'ru':>7}{'en':>7}{'cross':>7}{'MRR':>7}{'мс':>7}{'симв':>7}")
    for o in outs:
        m = o["metrics"]
        print(f"{o['name']:<22}{o['n_chunks']:>6}{o['config']['recall_ceiling_dev']:>8}"
              f"{m['all']['recall@5']:>7}{m['kk']['recall@5']:>7}"
              f"{m['ru']['recall@5']:>7}{m['en']['recall@5']:>7}{m['cross']['recall@5']:>7}"
              f"{m['all']['mrr@5']:>7}{m['ms_per_query']:>7}{m['avg_top_chars']:>7}")


if __name__ == "__main__":
    main()
