"""Оценка поиска: принимает любую функцию поиска search(question, k) -> [индексы фрагментов].

Фрагмент релевантен, если он из нужного документа и покрывает >= 80% цитаты evidence
(сравнение по нормализованному тексту: пробелы и переносы). Метрики — только для answerable:
Recall@5, MRR@5 — в целом, по kk / ru / en и для cross-lingual; время на запрос;
средний объём текста в топ-5. Результат сохраняется в results/<name>_<split>.json.
"""
import json
import platform
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd

from src.check_data import norm

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
COVER = 0.8


def quote_spans(docs, doc, evidence):
    """Все вхождения цитаты в нормализованный текст документа: [(start, end)]."""
    text, ev = docs[doc]["text"], norm(evidence)
    spans, pos = [], text.find(ev)
    while pos >= 0:
        spans.append((pos, pos + len(ev)))
        pos = text.find(ev, pos + 1)
    return spans


def is_relevant(chunk, doc, spans):
    if chunk["doc"] != doc:
        return False
    for s, e in spans:
        overlap = min(e, chunk["end"]) - max(s, chunk["start"])
        if overlap >= COVER * (e - s):
            return True
    return False


def load_questions(split):
    df = pd.read_csv(ROOT / "data" / "questions.csv", dtype=str, keep_default_na=False)
    if split != "all":
        df = df[df.split == split]
    return df


def evaluate(search, chunks, docs, name, config, split="dev", k=5, save=True):
    df = load_questions(split)
    rows = []
    for q in df.itertuples():
        if q.type != "answerable":
            continue
        spans = quote_spans(docs, q.document, q.evidence)
        if not spans:
            raise ValueError(f"{q.id}: цитата не найдена в {q.document} — запустите check_data")
        t = time.perf_counter()
        top = search(q.question, k)
        dt = time.perf_counter() - t
        rank = next((i + 1 for i, ci in enumerate(top) if is_relevant(chunks[ci], q.document, spans)), 0)
        # фрагмент из нужного документа, даже если цитату не покрывает
        doc_rank = next((i + 1 for i, ci in enumerate(top) if chunks[ci]["doc"] == q.document), 0)
        rows.append({
            "id": q.id, "group_id": q.group_id, "lang": q.lang, "cross": q.cross_lingual == "1",
            "question": q.question, "document": q.document, "evidence": q.evidence,
            "rank": rank, "doc_rank": doc_rank, "seconds": dt,
            "top_chars": sum(len(chunks[ci]["text"]) for ci in top),
            "top": [{"doc": chunks[ci]["doc"], "page": chunks[ci]["page"],
                     "text": chunks[ci]["text"][:300]} for ci in top],
        })

    def agg(part):
        if not part:
            return {"n": 0}
        return {
            "n": len(part),
            f"recall@{k}": round(sum(r["rank"] > 0 for r in part) / len(part), 3),
            f"mrr@{k}": round(sum(1 / r["rank"] for r in part if r["rank"]) / len(part), 3),
            f"doc_recall@{k}": round(sum(r["doc_rank"] > 0 for r in part) / len(part), 3),
        }

    groups = defaultdict(list)
    for r in rows:
        groups["all"].append(r)
        groups[r["lang"]].append(r)
        groups["cross" if r["cross"] else "mono"].append(r)
    metrics = {g: agg(groups[g]) for g in ["all", "kk", "ru", "en", "cross", "mono"]}
    metrics["ms_per_query"] = round(1000 * sum(r["seconds"] for r in rows) / len(rows), 1)
    metrics["avg_top_chars"] = round(sum(r["top_chars"] for r in rows) / len(rows))

    out = {
        "name": name, "split": split, "k": k, "config": config, "metrics": metrics,
        "n_chunks": len(chunks),
        "hardware": {"machine": "i5-12500H / 16GB / RTX 3050 Laptop 4GB", "os": platform.platform()},
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "questions": rows,
    }
    if save:
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / f"{name}_{split}.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def print_metrics(out):
    m = out["metrics"]
    print(f"\n=== {out['name']} ({out['split']}), фрагментов: {out['n_chunks']}")
    print(f"{'часть':<6}{'n':>4}{'R@5':>7}{'MRR':>7}{'docR@5':>8}")
    for g in ["all", "kk", "ru", "en", "cross", "mono"]:
        a = m[g]
        if a["n"]:
            print(f"{g:<6}{a['n']:>4}{a['recall@5']:>7}{a['mrr@5']:>7}{a['doc_recall@5']:>8}")
    print(f"время: {m['ms_per_query']} мс/запрос, текст в топ-5: {m['avg_top_chars']} симв.")


def print_errors(out, n=5):
    misses = [r for r in out["questions"] if r["rank"] == 0]
    print(f"\nПромахи: {len(misses)} из {len(out['questions'])}. Примеры:")
    for r in misses[:n]:
        print(f"\n[{r['id']}] {r['lang']} cross={r['cross']}: {r['question']}")
        print(f"  нужно: {r['document'][:60]} — «{r['evidence'][:100]}»")
        t = r["top"][0]
        print(f"  топ-1: {t['doc'][:60]} стр.{t['page']} — «{t['text'][:120]}»")
