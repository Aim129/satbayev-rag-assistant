"""Этап 3. Эмбеддинги: multilingual-e5-base / BGE-M3 / модель для казахского.
Всё остальное фиксировано: фрагменты 500/100 (выбор этапа 2), dense (NumPy), топ-5, dev.

Запуск:  .venv\\Scripts\\python -m src.run_embeddings [имя_варианта ...]
"""
import gc
import sys

import torch

from src.chunking import chunk_fixed, load_docs
from src.evaluate import evaluate, print_errors, print_metrics
from src.retrievers import DenseRetriever

# имя запуска, модель, fp16, batch size
VARIANTS = {
    "stage1_baseline": ("intfloat/multilingual-e5-base", False, 32),
    "stage3_bge_m3": ("BAAI/bge-m3", True, 8),
    # https://huggingface.co/shyngys879/kazakh-e5-rag-embedding (e5-base, дообучена на казахском)
    "stage3_kazakh_e5": ("shyngys879/kazakh-e5-rag-embedding", False, 32),
    # https://huggingface.co/Tim2190/granite-278m-kk (granite-embedding-278m-multilingual + казахский), без префиксов
    "stage3_granite_kk": ("Tim2190/granite-278m-kk", False, 32),
}


def main():
    names = sys.argv[1:] or list(VARIANTS)
    docs = load_docs()
    chunks = chunk_fixed(docs, 500, 100)
    outs = []
    for name in names:
        model, fp16, bs = VARIANTS[name]
        r = DenseRetriever(model, chunks, fp16=fp16, batch_size=bs)
        r.search("query warmup", 5)
        cfg = {"chunking": "fixed", "size": 500, "overlap": 100, "model": model,
               "fp16": fp16, "batch_size": bs, "max_seq_length": r.model.max_seq_length,
               "prefixes": [r.q_prefix, r.p_prefix], "search": "dense", "k": 5,
               "device": r.device, "index_seconds": round(r.index_seconds, 1),
               "vram_peak_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2)
               if r.device == "cuda" else None}
        out = evaluate(r.search, chunks, docs, name, cfg, split="dev")
        print_metrics(out)
        print(f"индексация {cfg['index_seconds']} с, пик VRAM {cfg['vram_peak_gb']} ГБ")
        print_errors(out, n=3)
        outs.append(out)
        del r
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    print("\n\nИТОГ (dev)")
    print(f"{'вариант':<20}{'R@5':>7}{'kk':>7}{'ru':>7}{'en':>7}{'cross':>7}{'mono':>7}{'MRR':>7}{'docR':>7}{'мс':>7}{'инд,с':>7}")
    for o in outs:
        m = o["metrics"]
        print(f"{o['name']:<20}{m['all']['recall@5']:>7}{m['kk']['recall@5']:>7}{m['ru']['recall@5']:>7}"
              f"{m['en']['recall@5']:>7}{m['cross']['recall@5']:>7}{m['mono']['recall@5']:>7}"
              f"{m['all']['mrr@5']:>7}{m['all']['doc_recall@5']:>7}{m['ms_per_query']:>7}"
              f"{o['config']['index_seconds']:>7}")


if __name__ == "__main__":
    main()
