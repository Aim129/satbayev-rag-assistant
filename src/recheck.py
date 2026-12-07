"""Выборочная перепроверка разметки Claude человеком (этап 6б, итоговый вариант rp11).

  .venv\\Scripts\\python -m src.recheck export    → results/stage6_recheck_dev.xlsx (30 вопросов, по 10 на kk/ru/en)
  .venv\\Scripts\\python -m src.recheck compare   → results/stage6_recheck_agreement.md

Оценки Claude в таблице не видны (лежат на скрытом листе claude), чтобы не подсказывать.
compare считает долю совпадений и каппу Коэна по каждому критерию и выписывает расхождения.
"""
import random
import sys
from pathlib import Path

import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SRC = RESULTS / "stage6_answers_qwen3_4b-instruct-2507-q4_K_M__rp11_dev.csv"
XLSX = RESULTS / "stage6_recheck_dev.xlsx"
REPORT = RESULTS / "stage6_recheck_agreement.md"
CRIT = ["faithful", "correct", "lang_ok", "refusal_ok"]
PER_LANG, SEED = 10, 42

INSTRUCTION = [
    "Выборочная перепроверка: 30 ответов итоговой модели (qwen3 + repeat_penalty 1.1), по 10 на kk / ru / en.",
    "",
    "Поставьте 1 или 0 в жёлтые колонки. Критерии те же, что в stage6_annotation_dev.xlsx:",
    "faithful — всё в ответе подтверждается фрагментами (отказ = 1).",
    "correct — совпадает с эталоном по сути; неполный ответ или неверная добавка → 0; для no_answer — 1, если отказ.",
    "lang_ok — ответ на языке вопроса (цитаты и названия документов на другом языке допустимы).",
    "refusal_ok — решение «отвечать / отказать» верное относительно фрагментов.",
    "notes — комментарий, если не уверены.",
    "",
    "Оценки Claude скрыты (лист claude). После разметки: python -m src.recheck compare",
]
COLS = [("id", 7), ("lang", 5), ("type", 10), ("question", 35), ("gold_answer", 45), ("fragments", 80),
        ("answer", 60), ("faithful", 8), ("correct", 8), ("lang_ok", 8), ("refusal_ok", 9), ("notes", 30)]


def read_src():
    return pd.read_csv(SRC, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def export():
    df = read_src()
    rnd = random.Random(SEED)
    ids = []
    for lg in ("kk", "ru", "en"):
        pool = sorted(df.loc[df["lang"] == lg, "id"])
        ids += sorted(rnd.sample(pool, PER_LANG))
    d = df.set_index("id").loc[ids]

    wb = Workbook()
    ws = wb.active
    ws.title = "Перепроверка"
    ws.append([c for c, _ in COLS])
    for i, (_, w) in enumerate(COLS, 1):
        ws.column_dimensions[ws.cell(1, i).column_letter].width = w
        ws.cell(1, i).font = Font(bold=True)
    for qid, r in d.iterrows():
        ws.append([qid, r["lang"], r["type"], r["question"], r["gold_answer"], r["context"], r["answer"],
                   None, None, None, None, None])
        for c in ws[ws.max_row]:
            c.alignment = Alignment(wrap_text=True, vertical="top")
        ws.row_dimensions[ws.max_row].height = 160
    n = ws.max_row
    fill = PatternFill("solid", fgColor="FFF2CC")
    for name in CRIT:
        col = ws.cell(1, [c for c, _ in COLS].index(name) + 1).column_letter
        dv = DataValidation(type="list", formula1='"0,1"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"{col}2:{col}{n}")
        for row in ws[f"{col}2:{col}{n}"]:
            row[0].fill = fill
    ws.freeze_panes = "D2"

    cl = wb.create_sheet("claude")
    cl.append(["id"] + CRIT + ["notes"])
    for qid, r in d.iterrows():
        cl.append([qid] + [int(r[k]) for k in CRIT] + [r["notes"]])
    cl.sheet_state = "hidden"

    info = wb.create_sheet("Инструкция", 0)
    info.column_dimensions["A"].width = 130
    for line in INSTRUCTION:
        info.append([line])
    info["A1"].font = Font(bold=True, size=13)
    wb.active = 1
    wb.save(XLSX)
    print(f"Сохранено: {XLSX} — {len(ids)} вопросов")


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def compare(path=XLSX):
    wb = load_workbook(path, read_only=True)
    rows = list(wb["Перепроверка"].iter_rows(values_only=True))
    head = rows[0]
    human = {r[0]: dict(zip(head, r)) for r in rows[1:] if r[0]}
    cl = list(wb["claude"].iter_rows(values_only=True))
    claude = {r[0]: dict(zip(cl[0], r)) for r in cl[1:]}
    lines = ["# Этап 6б. Перепроверка разметки Claude человеком", "",
             f"Итоговый вариант (qwen3 + repeat_penalty 1.1), {len(human)} вопросов dev, по 10 на kk/ru/en.", "",
             "| критерий | оценено | совпало | доля совпадений | каппа Коэна | среднее: человек / Claude |",
             "|---|---|---|---|---|---|"]
    diffs = []
    for k in CRIT:
        a, b = [], []
        for qid, h in human.items():
            v = h[k]
            if v is None or str(v).strip() == "":
                continue
            v = int(str(v).strip())
            if v not in (0, 1):
                raise SystemExit(f"{qid} {k}: только 0/1")
            a.append(v)
            b.append(int(claude[qid][k]))
            if v != b[-1]:
                diffs.append((qid, k, v, b[-1], h.get("notes") or "", claude[qid]["notes"] or ""))
        if not a:
            lines.append(f"| {k} | 0 | — | — | — | — |")
            continue
        same = sum(x == y for x, y in zip(a, b))
        lines.append(f"| {k} | {len(a)} | {same} | {same / len(a):.2f} | {kappa(a, b):.2f} | "
                     f"{sum(a) / len(a):.2f} / {sum(b) / len(b):.2f} |")
    lines += ["", "Каппа: > 0.8 — почти полное согласие, 0.6–0.8 — существенное, 0.4–0.6 — умеренное.", "",
              "## Расхождения", "", "| id | критерий | человек | Claude | комментарий человека | комментарий Claude |",
              "|---|---|---|---|---|---|"]
    lines += [f"| {q} | {k} | {h} | {c} | {hn} | {cn} |" for q, k, h, c, hn, cn in diffs]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "export":
        export()
    elif cmd == "compare":
        compare(Path(sys.argv[2]) if len(sys.argv) > 2 else XLSX)
    else:
        sys.exit("export | compare [файл.xlsx]")
