"""Сводка этапа 6 по CSV с ответами LLM.

Запуск:  .venv\\Scripts\\python -m src.summarize_llm
Читает results/stage6_answers_*_dev.csv.
- Автоматические подсказки (не результат, только для ориентира): доля отказов на answerable
  и на no_answer, совпадение языка ответа с языком вопроса, доля ответов со ссылкой [n], время.
- Ручная оценка (колонки faithful / correct / lang_ok / refusal_ok, значения 0/1): средние по
  всем, kk / ru / en и cross-lingual — считается только по заполненным ячейкам, с указанием n.
  refusal_ok оценивается на всех вопросах относительно показанных фрагментов: 1 — модель отказала,
  когда во фрагментах ответа нет, или ответила, когда он там есть (оцениваем LLM, а не поиск).
Разметка удобнее через слепую таблицу: python -m src.annotate export / import.
Результат: results/stage6_llm_summary.md
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MANUAL = ["faithful", "correct", "lang_ok", "refusal_ok"]


def pct(x):
    return f"{x:.2f}" if pd.notna(x) else "—"


def manual_block(df):
    lines = []
    parts = {"все": df, "kk": df[df.lang == "kk"], "ru": df[df.lang == "ru"], "en": df[df.lang == "en"],
             "cross": df[df.cross_lingual == "1"]}
    head = "| часть | " + " | ".join(f"{m} (n)" for m in MANUAL) + " |"
    lines += [head, "|" + "---|" * (len(MANUAL) + 1)]
    for name, p in parts.items():
        cells = []
        for m in MANUAL:
            v = pd.to_numeric(p[m], errors="coerce").dropna()
            cells.append(f"{pct(v.mean()) if len(v) else '—'} ({len(v)})")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


def main():
    files = sorted(RESULTS.glob("stage6_answers_*_dev.csv"))
    out = ["# Этап 6. LLM — сводка (dev)", "",
           "Одинаковые фрагменты (500/100, BGE-M3, топ-5 — `stage6_contexts_dev.json`) и одинаковый промпт для всех моделей; temperature 0, max 512 токенов.", "",
           "## Автоматические подсказки (не итоговые метрики)", "",
           "| модель | n | с/ответ | отказ на answerable | отказ на no_answer | язык = языку вопроса | есть ссылка [n] |",
           "|---|---|---|---|---|---|---|"]
    manual = []
    for f in files:
        df = pd.read_csv(f, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        model = f.stem.replace("stage6_answers_", "").replace("_dev", "")
        ans, na = df[df.type == "answerable"], df[df.type == "no_answer"]
        ref = df.auto_refusal == "1"
        out.append(
            f"| {model} | {len(df)} | {pd.to_numeric(df.seconds).mean():.1f} | "
            f"{ref[ans.index].mean():.2f} | {ref[na.index].mean():.2f} | "
            f"{(df.auto_lang == df.lang).mean():.2f} | {(df.auto_cited != '').mean():.2f} |")
        manual += ["", f"### {model}", ""] + manual_block(df)
    out += ["", "Отказ на answerable — плохо (если нужный фрагмент найден); отказ на no_answer — хорошо.",
            "", "## Ручная оценка (0/1)", ""] + manual
    path = RESULTS / "stage6_llm_summary.md"
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
