"""Этап 5. Реранкер: без него и с ним (BGE-M3 даёт 20 кандидатов → bge-reranker-v2-m3 → 5).
Фиксировано: фрагменты 500/100, dense BGE-M3 (выбор этапов 3–4), топ-5, dev.
Дополнительно считается Recall@20 у dense — потолок для реранкера (он не может найти то,
чего нет среди 20 кандидатов).

Запуск:  .venv\\Scripts\\python -m src.run_rerank
"""
import torch

from src.chunking import chunk_fixed, load_docs
from src.evaluate import evaluate, print_errors, print_metrics
from src.retrievers import DenseRetriever, RerankRetriever

BASE = {"chunking": "fixed", "size": 500, "overlap": 100, "search": "dense",
        "model": "BAAI/bge-m3", "fp16": True, "k": 5}
RERANKER = "BAAI/bge-reranker-v2-m3"  # https://huggingface.co/BAAI/bge-reranker-v2-m3


def main():
    docs = load_docs()
    chunks = chunk_fixed(docs, 500, 100)
    dense = DenseRetriever(BASE["model"], chunks, fp16=True, batch_size=8)
    dense.search("warmup", 5)

    # потолок: есть ли нужный фрагмент среди 20 кандидатов
    out20 = evaluate(dense.search, chunks, docs, "stage5_dense_top20", {**BASE, "k": 20},
                     split="dev", k=20, save=True)
    m20 = out20["metrics"]
    print(f"\nПотолок (dense Recall@20): all {m20['all']['recall@20']}, kk {m20['kk']['recall@20']}, "
          f"ru {m20['ru']['recall@20']}, en {m20['en']['recall@20']}, cross {m20['cross']['recall@20']}")

    torch.cuda.reset_peak_memory_stats()
    rr = RerankRetriever(dense, chunks, RERANKER, n_candidates=20, fp16=True, batch_size=8)
    rr.search("warmup", 5)
    outs = [evaluate(dense.search, chunks, docs, "stage3_bge_m3", {**BASE, "device": dense.device}, split="dev")]
    cfg = {**BASE, "reranker": RERANKER, "n_candidates": 20, "reranker_fp16": True,
           "reranker_max_length": 512, "device": rr.device,
           "vram_peak_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2)}
    outs.append(evaluate(rr.search, chunks, docs, "stage5_rerank20", cfg, split="dev"))

    for o in outs:
        print_metrics(o)
        print_errors(o, n=2)
    print(f"пик VRAM (BGE-M3 + реранкер): {cfg['vram_peak_gb']} ГБ")

    print("\n\nИТОГ (dev)")
    print(f"{'вариант':<18}{'R@5':>7}{'kk':>7}{'ru':>7}{'en':>7}{'cross':>7}{'mono':>7}{'MRR':>7}{'docR':>7}{'мс':>8}")
    for o in outs:
        m = o["metrics"]
        print(f"{o['name']:<18}{m['all']['recall@5']:>7}{m['kk']['recall@5']:>7}{m['ru']['recall@5']:>7}"
              f"{m['en']['recall@5']:>7}{m['cross']['recall@5']:>7}{m['mono']['recall@5']:>7}"
              f"{m['all']['mrr@5']:>7}{m['all']['doc_recall@5']:>7}{m['ms_per_query']:>8}")


if __name__ == "__main__":
    main()
