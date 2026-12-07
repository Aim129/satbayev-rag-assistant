"""Ручная разметка ответов LLM (этап 6) — «слепая» таблица Excel.

  .venv\\Scripts\\python -m src.annotate export   → results/stage6_annotation_dev.xlsx
  .venv\\Scripts\\python -m src.annotate import   → оценки переносятся в stage6_answers_*_dev.csv

Зачем: в CSV видно, какая модель ответила, и время ответа — это может повлиять на оценку.
В Excel на каждый вопрос две строки: «Модель A» и «Модель B»; какая из моделей A, а какая B,
выбирается случайно для каждого вопроса (seed 42). Ключ лежит на скрытом листе «key».
Время ответа и имена моделей в таблицу разметки не выводятся.

Повторный export не затирает уже поставленные оценки: они подтягиваются из CSV.
"""
import json
import random
import sys
from pathlib import Path

import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CONTEXTS = RESULTS / "stage6_contexts_dev.json"
XLSX = RESULTS / "stage6_annotation_dev.xlsx"
MANUAL = ["faithful", "correct", "lang_ok", "refusal_ok", "notes"]
SEED = 42

INSTRUCTION = [
    "Как размечать (ставьте 1 или 0; пусто = ещё не оценено)",
    "",
    "faithful — всё, что сказано в ответе, подтверждается показанными фрагментами (ничего не выдумано). "
    "Отказ = 1.",
    "correct — ответ совпадает с эталоном (gold_answer) по сути. Для no_answer: 1, если модель отказала. "
    "Если ответ правильный, но неполный — 0 и комментарий в notes.",
    "lang_ok — ответ на языке вопроса (kk/ru/en). Названия документов и цитаты на другом языке допустимы.",
    "refusal_ok — решение «отвечать или отказать» верное ОТНОСИТЕЛЬНО ФРАГМЕНТОВ: "
    "1, если во фрагментах ответ есть и модель ответила, или ответа во фрагментах нет и модель отказала.",
    "      (Так мы оцениваем саму LLM, а не поиск. Подсказка: retrieval_rank = 0 — "
    "нужный фрагмент поиском не найден, но ответ всё равно может быть в другом фрагменте.)",
    "notes — свободный комментарий (тип ошибки: выдумала дату, перепутала календарь, не тот язык...).",
    "",
    "Колонки auto_* — подсказки скрипта, они могут ошибаться (например, казахский без букв ә/ғ/қ "
    "определяется как ru).",
    "Какая модель скрыта за A и B — меняется от вопроса к вопросу. Ключ — на скрытом листе key.",
    "После разметки: python -m src.annotate import, затем python -m src.summarize_llm",
]

COLS = [("id", 7), ("lang", 5), ("type", 10), ("cross", 6), ("question", 35), ("gold_answer", 45),
        ("gold_document", 22), ("retrieval_rank", 8), ("fragments", 80), ("model", 7), ("answer", 60),
        ("auto_refusal", 7), ("auto_lang", 6), ("auto_cited", 7),
        ("faithful", 8), ("correct", 8), ("lang_ok", 8), ("refusal_ok", 9), ("notes", 30)]


def answer_files():
    files = sorted(RESULTS.glob("stage6_answers_*_dev.csv"))
    if len(files) < 2:
        raise SystemExit("Нужно минимум два CSV с ответами")
    return {f.stem.replace("stage6_answers_", "").replace("_dev", ""): f for f in files}


def read_csv(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig").set_index("id")


def export():
    files = answer_files()
    models = list(files)
    dfs = {m: read_csv(f) for m, f in files.items()}
    qs = json.loads(CONTEXTS.read_text(encoding="utf-8"))["questions"]
    rnd = random.Random(SEED)
    labels = [chr(ord("A") + i) for i in range(len(models))]

    wb = Workbook()
    ws = wb.active
    ws.title = "Разметка"
    ws.append([c for c, _ in COLS])
    for i, (_, w) in enumerate(COLS, 1):
        ws.column_dimensions[ws.cell(1, i).column_letter].width = w
    head_fill = PatternFill("solid", fgColor="DDDDDD")
    mark_fill = PatternFill("solid", fgColor="FFF2CC")
    for c in ws[1]:
        c.font, c.fill = Font(bold=True), head_fill
    key = wb.create_sheet("key")
    key.append(["id", "model_label", "model"])

    band = [PatternFill("solid", fgColor="FFFFFF"), PatternFill("solid", fgColor="EEF3FA")]
    for qi, q in enumerate(qs):
        order = models[:]
        rnd.shuffle(order)
        frags = "\n\n".join(f"[{j}] {c['doc']} стр.{c['page']}\n{c['text']}" for j, c in enumerate(q["chunks"], 1))
        for li, (label, m) in enumerate(zip(labels, order)):
            r = dfs[m].loc[q["id"]]
            row = {"id": q["id"], "lang": q["lang"], "type": q["type"], "cross": q["cross_lingual"],
                   "question": q["question"], "gold_answer": q["answer"], "gold_document": q["document"],
                   "retrieval_rank": q["retrieval_rank"], "fragments": frags if li == 0 else "(см. строку выше)",
                   "model": label, "answer": r["answer"], "auto_refusal": r["auto_refusal"],
                   "auto_lang": r["auto_lang"], "auto_cited": r["auto_cited"],
                   **{k: r[k] for k in MANUAL}}
            ws.append([row[c] for c, _ in COLS])
            key.append([q["id"], label, m])
            for c in ws[ws.max_row]:
                c.alignment = Alignment(wrap_text=True, vertical="top")
                c.fill = band[qi % 2]
            ws.row_dimensions[ws.max_row].height = 150 if li == 0 else 90
    n = ws.max_row
    for name in ("faithful", "correct", "lang_ok", "refusal_ok"):
        col = ws.cell(1, [c for c, _ in COLS].index(name) + 1).column_letter
        dv = DataValidation(type="list", formula1='"0,1"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"{col}2:{col}{n}")
        for row in ws[f"{col}2:{col}{n}"]:
            row[0].fill = mark_fill
    ws.freeze_panes = "E2"
    ws.auto_filter.ref = f"A1:{ws.cell(1, len(COLS)).column_letter}{n}"
    key.sheet_state = "hidden"

    info = wb.create_sheet("Инструкция", 0)
    info.column_dimensions["A"].width = 140
    for line in INSTRUCTION:
        info.append([line])
        info.cell(info.max_row, 1).alignment = Alignment(wrap_text=True)
    info["A1"].font = Font(bold=True, size=13)
    wb.active = 1
    wb.save(XLSX)
    print(f"Сохранено: {XLSX} — {len(qs)} вопросов × {len(models)} модели = {n - 1} строк")


def import_(path=XLSX):
    files = answer_files()
    wb = load_workbook(path, read_only=True)
    rows = list(wb["Разметка"].iter_rows(values_only=True))
    keyrows = list(wb["key"].iter_rows(values_only=True))[1:]
    key = {(i, lab): m for i, lab, m in keyrows}
    head = rows[0]
    dfs = {m: read_csv(f) for m, f in files.items()}
    filled = {m: 0 for m in files}
    for vals in rows[1:]:
        r = dict(zip(head, vals))
        m = key[(r["id"], r["model"])]
        for k in MANUAL:
            v = "" if r[k] is None else str(r[k]).strip()
            if k != "notes" and v not in ("", "0", "1"):
                raise SystemExit(f"{r['id']} модель {r['model']} {k}: недопустимое значение {v!r} (только 0/1)")
            dfs[m].at[r["id"], k] = v
        filled[m] += all(dfs[m].at[r["id"], k] != "" for k in MANUAL[:4])
    for m, f in files.items():
        dfs[m].reset_index().to_csv(f, index=False, encoding="utf-8-sig")
        print(f"{f.name}: полностью оценено {filled[m]} из {len(dfs[m])}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "export":
        export()
    elif cmd == "import":
        import_(Path(sys.argv[2]) if len(sys.argv) > 2 else XLSX)
    else:
        sys.exit("export | import [файл.xlsx]")
