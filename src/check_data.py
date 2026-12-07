"""Проверка данных: docs/*.txt и data/questions.csv.

Запуск:
    .venv\\Scripts\\python -m src.check_data
    .venv\\Scripts\\python -m src.check_data --questions tests/fixtures/questions.csv --docs tests/fixtures/docs

ОШИБКА  — данные нельзя использовать, пока не исправлено.
ВНИМАНИЕ — подозрительно, стоит посмотреть глазами.
Код выхода 1, если есть хотя бы одна ОШИБКА.
"""
import argparse
import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

COLUMNS = ["id", "group_id", "lang", "question", "answer", "document",
           "evidence", "type", "split", "cross_lingual"]
LANGS = {"kk", "ru", "en"}
TYPES = {"answerable", "no_answer"}
SPLITS = {"dev", "test"}
DEV_SHARE, NO_ANSWER_SHARE, TOLERANCE = 0.70, 0.20, 0.10

KK_LETTERS = set("әғқңөұүһіӘҒҚҢӨҰҮҺІ")


def norm(text: str) -> str:
    """Нормализация для поиска цитаты: переносы слов, неразрывные пробелы, пробелы/переносы строк."""
    text = text.replace("­", "").replace(" ", " ")
    text = re.sub(r"-\s*\n\s*", "", text)          # пере-\nнос -> перенос
    return re.sub(r"\s+", " ", text).strip()


def doc_lang(text: str) -> str:
    """Грубое определение языка документа по буквам."""
    cyr = sum(1 for c in text if "а" <= c.lower() <= "я" or c in "ёЁ")
    kk = sum(1 for c in text if c in KK_LETTERS)
    lat = sum(1 for c in text if "a" <= c.lower() <= "z")
    if 0.2 < lat / max(1, cyr + kk + lat) < 0.8:
        return "multi"   # двуязычный/трёхъязычный документ (например, календарь kk/ru/en)
    if cyr + kk < lat:
        return "en"
    return "kk" if kk > 0.01 * (cyr + kk) else "ru"


class Report:
    def __init__(self):
        self.errors, self.warnings = [], []

    def err(self, msg):
        self.errors.append(msg)

    def warn(self, msg):
        self.warnings.append(msg)


def check_docs(docs_dir: Path, rep: Report) -> dict:
    """Читает документы; возвращает {имя файла: (нормализованный текст, язык)}."""
    docs = {}
    if not docs_dir.is_dir():
        rep.err(f"Папка документов не найдена: {docs_dir}")
        return docs
    files = sorted(docs_dir.glob("*.txt"))
    if not files:
        rep.err(f"В {docs_dir} нет .txt файлов")
    for f in files:
        try:
            raw = f.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            rep.err(f"Документ не в UTF-8: {f.name}")
            continue
        if raw.startswith("﻿"):
            rep.warn(f"Документ с BOM (будет убран при чтении): {f.name}")
            raw = raw[1:]
        if len(raw.strip()) < 200:
            rep.warn(f"Документ почти пустой ({len(raw.strip())} симв.): {f.name}")
        docs[f.name] = (norm(raw), doc_lang(raw))
    return docs


def check_questions(path: Path, docs: dict, rep: Report) -> list:
    if not path.is_file():
        rep.err(f"Файл вопросов не найден: {path}")
        return []
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            rep.err(f"Нет колонок: {missing}")
            return []
        rows = list(reader)
    if not rows:
        rep.err("questions.csv пуст")
        return rows

    ids = Counter(r["id"].strip() for r in rows)
    for i, n in ids.items():
        if n > 1:
            rep.err(f"id {i!r} повторяется {n} раз")

    for n, r in enumerate(rows, start=2):  # строка 1 — заголовок
        r = {k: (v or "").strip() for k, v in r.items()}
        where = f"строка {n} (id={r['id'] or '?'})"
        for col in ["id", "group_id", "lang", "question", "type", "split", "cross_lingual"]:
            if not r[col]:
                rep.err(f"{where}: пустое поле {col}")
        if r["lang"] and r["lang"] not in LANGS:
            rep.err(f"{where}: lang={r['lang']!r}, ожидается kk/ru/en")
        if r["type"] and r["type"] not in TYPES:
            rep.err(f"{where}: type={r['type']!r}, ожидается answerable/no_answer")
        if r["split"] and r["split"] not in SPLITS:
            rep.err(f"{where}: split={r['split']!r}, ожидается dev/test")
        if r["cross_lingual"] and r["cross_lingual"] not in {"0", "1"}:
            rep.err(f"{where}: cross_lingual={r['cross_lingual']!r}, ожидается 0/1")

        if r["type"] == "no_answer":
            if r["document"] or r["evidence"]:
                rep.err(f"{where}: no_answer, но document/evidence не пустые")
            if r["cross_lingual"] == "1":
                rep.warn(f"{where}: no_answer с cross_lingual=1 (документа нет)")
            continue
        if r["type"] != "answerable":
            continue

        for col in ["answer", "document", "evidence"]:
            if not r[col]:
                rep.err(f"{where}: answerable, но пустое поле {col}")
        doc = r["document"]
        if not doc:
            continue
        if doc not in docs:
            rep.err(f"{where}: документ не найден в docs/: {doc!r}")
            continue
        text, dlang = docs[doc]
        if r["evidence"]:
            ev = norm(r["evidence"])
            if ev not in text:
                hint = " (найдена без учёта регистра)" if ev.lower() in text.lower() else ""
                rep.err(f"{where}: цитата не найдена в {doc}{hint}: «{ev[:70]}…»")
            elif len(ev) < 15:
                rep.warn(f"{where}: очень короткая цитата ({len(ev)} симв.)")
        if r["lang"] in LANGS and r["cross_lingual"] in {"0", "1"} and dlang != "multi":
            expected = "1" if r["lang"] != dlang else "0"
            if r["cross_lingual"] != expected:
                rep.warn(f"{where}: cross_lingual={r['cross_lingual']}, но вопрос {r['lang']}, "
                         f"документ похож на {dlang}")
    return rows


def check_groups_and_balance(rows: list, rep: Report):
    groups = defaultdict(list)
    for r in rows:
        groups[r["group_id"].strip()].append({k: (v or "").strip() for k, v in r.items()})

    for g, items in groups.items():
        splits = {r["split"] for r in items}
        if len(splits) > 1:
            rep.err(f"group_id {g}: переводы разорваны между частями {sorted(splits)}")
        langs = Counter(r["lang"] for r in items)
        dup = [l for l, c in langs.items() if c > 1]
        if dup:
            rep.err(f"group_id {g}: несколько вопросов на одном языке {dup}")
        if len({r["type"] for r in items}) > 1:
            rep.err(f"group_id {g}: разный type у переводов")
        if len({r["document"] for r in items}) > 1:
            rep.err(f"group_id {g}: разные document у переводов")
    singles = [g for g, items in groups.items() if len(items) == 1]
    if singles:
        rep.warn(f"Групп из одного вопроса (без переводов): {len(singles)} из {len(groups)}")

    n = len(rows)
    dev = sum(1 for r in rows if r["split"].strip() == "dev")
    na = sum(1 for r in rows if r["type"].strip() == "no_answer")
    if abs(dev / n - DEV_SHARE) > TOLERANCE:
        rep.warn(f"Перекос split: dev {dev}/{n} = {dev / n:.0%} (цель {DEV_SHARE:.0%})")
    if abs(na / n - NO_ANSWER_SHARE) > TOLERANCE:
        rep.warn(f"Доля no_answer {na}/{n} = {na / n:.0%} (цель ~{NO_ANSWER_SHARE:.0%})")
    for lang in sorted(LANGS):
        part = [r for r in rows if r["lang"].strip() == lang]
        if not part:
            rep.warn(f"Нет вопросов на языке {lang}")
            continue
        d = sum(1 for r in part if r["split"].strip() == "dev")
        if abs(d / len(part) - DEV_SHARE) > TOLERANCE:
            rep.warn(f"Перекос split для {lang}: dev {d}/{len(part)} = {d / len(part):.0%}")


def summary(rows: list):
    def c(key):
        return dict(Counter(r[key].strip() for r in rows))
    print(f"Вопросов: {len(rows)}, групп: {len({r['group_id'] for r in rows})}")
    for key in ["lang", "type", "split", "cross_lingual"]:
        print(f"  {key}: {c(key)}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="data/questions.csv")
    ap.add_argument("--docs", default="docs")
    a = ap.parse_args(argv)

    rep = Report()
    docs = check_docs(Path(a.docs), rep)
    print(f"Документов: {len(docs)} " + str(dict(Counter(l for _, l in docs.values()))))
    rows = check_questions(Path(a.questions), docs, rep)
    if rows:
        check_groups_and_balance(rows, rep)
        summary(rows)

    for w in rep.warnings:
        print("ВНИМАНИЕ:", w)
    for e in rep.errors:
        print("ОШИБКА:", e)
    print(f"\nИтого: ошибок {len(rep.errors)}, предупреждений {len(rep.warnings)}")
    return 1 if rep.errors else 0


if __name__ == "__main__":
    sys.exit(main())
