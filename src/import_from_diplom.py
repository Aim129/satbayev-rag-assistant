"""Перенос данных из старого проекта ../diplom (разовый шаг подготовки).

1) docs/: тексты официальных документов из diplom/data/processed/pages.jsonl
   (текст уже извлечён PyMuPDF/OCR). Страницы разделены символом \\f (form feed),
   поэтому номер страницы можно восстановить: page = text[:pos].count("\\f") + 1.
2) data/questions.csv: вопросы и эталоны из diplom/data/evaluation/test_set.jsonl.
   Цитата evidence берётся из data/evidence_manual.json (выбрана вручную по тексту
   документа); если её нет — автоматический кандидат (лучшее окно строк страницы
   по совпадению чисел и слов с эталоном), который нужно проверить глазами.
   Новое разбиение dev/test 70/30 по group_id (seed 42), стратификация по type.

Запуск:  .venv\\Scripts\\python -m src.import_from_diplom [--draft]
--draft: печатает пары «эталон → цитата» для ручной проверки.
"""
import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

OLD = Path(__file__).resolve().parents[2] / "diplom" / "data"
ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
OUT = ROOT / "data" / "questions.csv"
MANUAL = ROOT / "data" / "evidence_manual.json"

# Документы, которые не переносим (причина — в отчёте/summary)
SKIP_DOCS = {
    "Этический кодекс обучающихся 2024.pdf",  # кириллица извлечена латиницей (шрифт без ToUnicode)
}
# Трёхъязычные документы (строки таблиц на kk / ru / en): вопрос на любом из трёх
# языков не считается межъязыковым.
MULTILINGUAL_DOCS = {
    "Академический календарь 2025-2026.pdf",
    "Академический календарь 2026-2027.pdf",
    "Рабочий учебный план 6B06102 Computer Science 2024-2025.pdf",
    "Рабочий учебный план 7M06102 Machine Learning and Data Science 2024-2025.pdf",
}
SKIP_TYPES = {"multi_doc"}  # формат допускает только один document и одну цитату

COLUMNS = ["id", "group_id", "lang", "question", "answer", "document",
           "evidence", "type", "split", "cross_lingual"]


from src.check_data import norm  # noqa: E402  (та же нормализация, что при проверке)


def txt_name(doc: str) -> str:
    return Path(doc).stem + ".txt"


def load_pages():
    pages = defaultdict(dict)
    for line in open(OLD / "processed" / "pages.jsonl", encoding="utf-8"):
        r = json.loads(line)
        pages[r["doc"]][int(r["page"])] = r["text"]
    return pages


def doc_languages():
    """Язык документа = преобладающий язык его фрагментов в старом индексе."""
    cnt = defaultdict(Counter)
    for line in open(OLD / "processed" / "chunks.jsonl", encoding="utf-8"):
        m = json.loads(line)["meta"]
        if isinstance(m, str):
            import ast
            m = ast.literal_eval(m)
        cnt[m["doc"]][m.get("lang", "ru")] += 1
    return {d: c.most_common(1)[0][0] for d, c in cnt.items()}


def write_docs(pages):
    DOCS.mkdir(exist_ok=True)
    for doc, pp in pages.items():
        if doc in SKIP_DOCS:
            continue
        n = max(pp)
        text = "\n\f\n".join(pp.get(i, "") for i in range(1, n + 1))
        (DOCS / txt_name(doc)).write_text(text, encoding="utf-8")


# ---------- автоматический кандидат цитаты ----------
def tokens(s):
    s = s.lower().replace("ё", "е")
    nums = set(re.findall(r"\d+(?:[.,]\d+)?", s))
    words = {w[:5] for w in re.findall(r"[a-zа-яәғқңөұүһі]{4,}", s)}
    return nums, words


def best_window(page_text, answer, max_len=150):
    lines = [l.strip() for l in page_text.split("\n") if l.strip()]
    an, aw = tokens(answer)
    page_norm = norm(page_text)
    best = (0, "")
    for i in range(len(lines)):
        win = ""
        for j in range(i, min(i + 4, len(lines))):
            win = (win + " " + lines[j]).strip()
            if len(win) > max_len:
                break
            n, w = tokens(win)
            score = 3 * len(n & an) + len(w & aw)
            # цитата должна находиться в документе после той же нормализации,
            # что в check_data (перенос «слово-\nслово» склеивается)
            if score > best[0] and norm(win) in page_norm:
                best = (score, win)
    return best


def split_groups(rows):
    by_type = defaultdict(list)
    for g, items in rows.items():
        by_type[items[0]["type"]].append(g)
    rnd = random.Random(42)
    split = {}
    for t, groups in sorted(by_type.items()):
        groups.sort()
        rnd.shuffle(groups)
        n_test = round(0.3 * len(groups))
        for k, g in enumerate(groups):
            split[g] = "test" if k < n_test else "dev"
    return split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", action="store_true")
    a = ap.parse_args()

    pages = load_pages()
    write_docs(pages)
    langs = doc_languages()
    manual = json.loads(MANUAL.read_text(encoding="utf-8")) if MANUAL.exists() else {}

    old = [json.loads(l) for l in open(OLD / "evaluation" / "test_set.jsonl", encoding="utf-8")]
    skipped = Counter()
    groups = defaultdict(list)
    for q in old:
        if q["type"] in SKIP_TYPES:
            skipped[q["type"]] += 1
            continue
        if any(gd["doc"] in SKIP_DOCS for gd in q["gold"]):
            skipped["skip_doc"] += 1
            continue
        groups[q["group"]].append(q)

    rows, review = {}, []
    for g, items in groups.items():
        q0 = items[0]
        answerable = q0["answerable"]
        doc = evidence = ""
        if answerable:
            if g in manual:
                if manual[g] is None:          # вручную признано: одной цитатой не подтвердить
                    skipped["no_single_quote"] += len(items)
                    continue
                doc, evidence = manual[g]["doc"], manual[g]["evidence"]
                src = "manual"
            else:
                cands = []
                for gd in q0["gold"]:
                    text = pages[gd["doc"]].get(int(gd["page"]), "")
                    s, w = best_window(text, q0["answer"])
                    cands.append((s, w, gd["doc"], gd["page"]))
                s, evidence, doc, page = max(cands)
                src = f"auto score={s} p.{page}"
            review.append((g, q0["q"], q0["answer"], doc, evidence, src))
        t = "answerable" if answerable else "no_answer"
        rows[g] = [{
            "id": q["id"], "group_id": g, "lang": q["lang"], "question": q["q"],
            "answer": q["answer"] if answerable else "",
            "document": txt_name(doc) if doc else "", "evidence": evidence, "type": t,
            "cross_lingual": "1" if answerable and doc not in MULTILINGUAL_DOCS
                             and q["lang"] != langs.get(doc, "ru") else "0",
        } for q in items]

    split = split_groups(rows)
    with OUT.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        for g in sorted(rows, key=lambda g: rows[g][0]["id"]):
            for r in rows[g]:
                w.writerow({**r, "split": split[g]})

    n = sum(len(v) for v in rows.values())
    print(f"docs/: {len(list(DOCS.glob('*.txt')))} файлов; questions.csv: {n} вопросов, {len(rows)} групп")
    print("Пропущено:", dict(skipped))
    if a.draft:
        for g, q, ans, doc, ev, src in review:
            print(f"\n[{g}] {src} | {doc[:45]}\n  Q: {q}\n  A: {ans[:230]}\n  E: {ev}")


if __name__ == "__main__":
    main()
