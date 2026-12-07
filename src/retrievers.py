"""Функции поиска. Любой поисковик — объект с методом search(question, k) -> [индексы фрагментов].

DenseRetriever: эмбеддинги sentence-transformers + косинусная близость (NumPy).
Эмбеддинги фрагментов кэшируются в cache/ (ключ — модель + параметры разбиения).
"""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache"

# Префиксы, которых требует модель (у e5 — "query: " / "passage: ")
PREFIXES = {
    "intfloat/multilingual-e5-base": ("query: ", "passage: "),
    "intfloat/multilingual-e5-small": ("query: ", "passage: "),
    "intfloat/multilingual-e5-large": ("query: ", "passage: "),
    "shyngys879/kazakh-e5-rag-embedding": ("query: ", "passage: "),
    # BGE-M3: без префиксов (по карточке модели)
}


def _key(model_name, chunks):
    h = hashlib.md5()
    h.update(model_name.encode())
    for c in chunks:
        h.update(f"{c['doc']}|{c['start']}|{c['end']}".encode())
    return h.hexdigest()[:12]


class DenseRetriever:
    def __init__(self, model_name, chunks, device=None, batch_size=32, fp16=False):
        import torch
        from sentence_transformers import SentenceTransformer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=self.device)
        self.model.max_seq_length = min(self.model.max_seq_length, 512)  # одинаково для всех моделей
        if fp16 and self.device == "cuda":
            self.model.half()
        self.q_prefix, self.p_prefix = PREFIXES.get(model_name, ("", ""))
        self.chunks = chunks

        CACHE.mkdir(exist_ok=True)
        path = CACHE / f"emb_{model_name.replace('/', '_')}_{_key(model_name, chunks)}.npy"
        if path.exists():
            self.emb = np.load(path)
            self.index_seconds = json.loads(path.with_suffix(".json").read_text())["seconds"]
        else:
            import time
            t = time.perf_counter()
            self.emb = self.model.encode(
                [self.p_prefix + c["text"] for c in chunks], batch_size=batch_size,
                normalize_embeddings=True, show_progress_bar=True, convert_to_numpy=True,
            ).astype(np.float32)
            self.index_seconds = time.perf_counter() - t
            np.save(path, self.emb)
            path.with_suffix(".json").write_text(json.dumps({"seconds": self.index_seconds}))

    def encode_passages(self, texts, batch_size=8):
        """Эмбеддинги новых фрагментов (этап 8: добавление документа в базу знаний)."""
        return self.model.encode([self.p_prefix + t for t in texts], batch_size=batch_size,
                                 normalize_embeddings=True, show_progress_bar=False,
                                 convert_to_numpy=True).astype(np.float32)

    def save_cache(self):
        """Сохранить текущие эмбеддинги под ключом текущего списка фрагментов."""
        path = CACHE / f"emb_{self.model_name.replace('/', '_')}_{_key(self.model_name, self.chunks)}.npy"
        CACHE.mkdir(exist_ok=True)
        np.save(path, self.emb)
        path.with_suffix(".json").write_text(json.dumps({"seconds": self.index_seconds}))
        return path

    def search(self, question, k=5):
        q = self.model.encode([self.q_prefix + question], normalize_embeddings=True,
                              convert_to_numpy=True)[0].astype(np.float32)
        scores = self.emb @ q
        top = np.argpartition(-scores, min(k, len(scores) - 1))[:k]
        return top[np.argsort(-scores[top])].tolist()


# ---------- лексический поиск ----------
import re as _re

_WORD = _re.compile(r"\w+", _re.UNICODE)


def word_tokens(text):
    """Слова в нижнем регистре (ё → е). Без стемминга."""
    return _WORD.findall(text.lower().replace("ё", "е"))


def char_ngrams(text, n=4):
    """Символьные n-граммы внутри слов (слово обрамляется пробелами): «кредит» → « кре», «кред», …
    Частично заменяет стемминг: «кредитов» и «кредиты» делят большинство n-грамм."""
    grams = []
    for w in word_tokens(text):
        w = f" {w} "
        if len(w) <= n:
            grams.append(w)
        else:
            grams.extend(w[i:i + n] for i in range(len(w) - n + 1))
    return grams


class BM25Retriever:
    def __init__(self, chunks, tokenizer=word_tokens, k1=1.5, b=0.75):
        from rank_bm25 import BM25Okapi
        self.tokenizer = tokenizer
        self.bm25 = BM25Okapi([tokenizer(c["text"]) for c in chunks], k1=k1, b=b)

    def search(self, question, k=5):
        scores = self.bm25.get_scores(self.tokenizer(question))
        top = np.argpartition(-scores, min(k, len(scores) - 1))[:k]
        return top[np.argsort(-scores[top])].tolist()


class HybridRetriever:
    """Гибрид через Reciprocal Rank Fusion: score = Σ 1 / (rrf_k + rank) по каждому поисковику.
    Каждый поисковик отдаёт depth кандидатов. Шкалы оценок (косинус, BM25) не смешиваются — только ранги."""

    def __init__(self, retrievers, depth=50, rrf_k=60):
        self.retrievers, self.depth, self.rrf_k = retrievers, depth, rrf_k

    def search(self, question, k=5):
        fused = {}
        for r in self.retrievers:
            for rank, ci in enumerate(r.search(question, self.depth), start=1):
                fused[ci] = fused.get(ci, 0.0) + 1.0 / (self.rrf_k + rank)
        return sorted(fused, key=fused.get, reverse=True)[:k]


class RerankRetriever:
    """Двухэтапный поиск: base отдаёт n_candidates фрагментов, cross-encoder
    (вопрос и фрагмент подаются в модель вместе) пересчитывает их оценки и оставляет k лучших."""

    def __init__(self, base, chunks, model_name="BAAI/bge-reranker-v2-m3", n_candidates=20,
                 fp16=True, batch_size=8, max_length=512, device=None):
        import torch
        from sentence_transformers import CrossEncoder

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.base, self.chunks, self.n = base, chunks, n_candidates
        self.batch_size = batch_size
        self.model = CrossEncoder(model_name, max_length=max_length, device=self.device)
        if fp16 and self.device == "cuda":
            self.model.model.half()

    def search(self, question, k=5):
        cand = self.base.search(question, self.n)
        scores = self.model.predict([(question, self.chunks[ci]["text"]) for ci in cand],
                                    batch_size=self.batch_size, show_progress_bar=False)
        order = np.argsort(-np.asarray(scores, dtype=np.float32))
        return [cand[i] for i in order[:k]]
