"""Этап 4. Поиск: BM25 по словам / BM25 по символьным 4-граммам / эмбеддинги (BGE-M3) / гибрид (RRF).
Фиксировано: фрагменты 500/100, BGE-M3 (выбор этапа 3), топ-5, dev.

Запуск:  .venv\\Scripts\\python -m src.run_search
"""
from src.chunking import chunk_fixed, load_docs
from src.evaluate import evaluate, print_errors, print_metrics
from src.retrievers import BM25Retriever, DenseRetriever, HybridRetriever, char_ngrams, word_tokens

MODEL = "BAAI/bge-m3"
BASE = {"chunking": "fixed", "size": 500, "overlap": 100, "k": 5}


def main():
    docs = load_docs()
    chunks = chunk_fixed(docs, 500, 100)
    dense = DenseRetriever(MODEL, chunks, fp16=True, batch_size=8)
    dense.search("warmup", 5)
    bm25_w = BM25Retriever(chunks, word_tokens)
    bm25_c = BM25Retriever(chunks, char_ngrams)

    variants = [
        ("stage4_bm25_words", bm25_w, {"search": "bm25", "tokens": "words", "k1": 1.5, "b": 0.75}),
        ("stage4_bm25_char4", bm25_c, {"search": "bm25", "tokens": "char 4-grams", "k1": 1.5, "b": 0.75}),
        ("stage3_bge_m3", dense, {"search": "dense", "model": MODEL, "fp16": True}),
        ("stage4_hybrid_words", HybridRetriever([dense, bm25_w]),
         {"search": "hybrid RRF", "parts": ["dense bge-m3", "bm25 words"], "depth": 50, "rrf_k": 60}),
        ("stage4_hybrid_char4", HybridRetriever([dense, bm25_c]),
         {"search": "hybrid RRF", "parts": ["dense bge-m3", "bm25 char4"], "depth": 50, "rrf_k": 60}),
    ]
    outs = []
    for name, r, cfg in variants:
        out = evaluate(r.search, chunks, docs, name, {**BASE, **cfg, "device": dense.device}, split="dev")
        print_metrics(out)
        print_errors(out, n=2)
        outs.append(out)

    print("\n\nИТОГ (dev)")
    print(f"{'вариант':<22}{'R@5':>7}{'kk':>7}{'ru':>7}{'en':>7}{'cross':>7}{'mono':>7}{'MRR':>7}{'docR':>7}{'мс':>7}")
    for o in outs:
        m = o["metrics"]
        print(f"{o['name']:<22}{m['all']['recall@5']:>7}{m['kk']['recall@5']:>7}{m['ru']['recall@5']:>7}"
              f"{m['en']['recall@5']:>7}{m['cross']['recall@5']:>7}{m['mono']['recall@5']:>7}"
              f"{m['all']['mrr@5']:>7}{m['all']['doc_recall@5']:>7}{m['ms_per_query']:>7}")


if __name__ == "__main__":
    main()
