"""Загрузка документов и разбиение на фрагменты.

Текст документа нормализуется (как в check_data.norm) постранично, страницы
склеиваются через пробел. У каждого фрагмента храним смещения start/end в этом
нормализованном тексте — по ним оценка точно считает, какую часть цитаты покрывает
фрагмент.
"""
import re
from bisect import bisect_right
from pathlib import Path

from src.check_data import norm

ROOT = Path(__file__).resolve().parents[1]


def load_docs(docs_dir=ROOT / "docs"):
    """{имя файла: {"text": нормализованный текст, "page_starts": [смещение начала стр.]}}"""
    docs = {}
    for f in sorted(Path(docs_dir).glob("*.txt")):
        pages = f.read_text(encoding="utf-8").split("\f")
        parts, starts, pos = [], [], 0
        for p in pages:
            t = norm(p)
            starts.append(pos)
            parts.append(t)
            pos += len(t) + 1  # +1 — пробел между страницами
        docs[f.name] = {"text": " ".join(parts), "page_starts": starts}
    return docs


def chunk_fixed(docs, size=500, overlap=100):
    """Скользящее окно по символам; конец окна сдвигается до ближайшего пробела,
    чтобы не резать слова (не более чем на 30 символов)."""
    chunks = []
    step = size - overlap
    for name, d in docs.items():
        text, n = d["text"], len(d["text"])
        start = 0
        while start < n:
            end = min(start + size, n)
            if end < n:
                sp = text.find(" ", end)
                if 0 <= sp - end <= 30:
                    end = sp
            chunks.append(make_chunk(name, d, start, end))
            if end >= n:
                break
            start += step
            # начало тоже по границе слова
            sp = text.find(" ", start)
            if 0 <= sp - start <= 30:
                start = sp + 1
    return chunks


def make_chunk(name, d, start, end):
    page = bisect_right(d["page_starts"], start)
    return {"doc": name, "page": page, "start": start, "end": end,
            "text": d["text"][start:end]}


# Начало пункта: «4.1 », «3.12.2 », «12.1. » перед словом с заглавной буквы.
# Даты (14.12.2026) не подходят: после числа должен идти пробел.
SECTION_RE = re.compile(r"(?:(?<=\s)|^)((?:\d{1,2}\.){1,3}\d{0,2})\.?\s(?=[А-ЯЁA-ZӘҒҚҢӨҰҮҺІ«])")


def chunk_sections(docs, size=500, overlap=100):
    """Разбиение по пунктам документа: границы фрагментов — начала пунктов.
    Соседние короткие пункты склеиваются, пока фрагмент <= size; длинный пункт режется
    окном size/overlap. Документы без нумерации (календари, таблицы) — окном size/overlap."""
    chunks = []
    for name, d in docs.items():
        text, n = d["text"], len(d["text"])
        bounds = [m.start(1) for m in SECTION_RE.finditer(text)]
        if not bounds:
            chunks += chunk_fixed({name: d}, size, overlap)
            continue
        bounds = sorted(set([0] + bounds + [n]))
        sections = list(zip(bounds[:-1], bounds[1:]))
        cur_s, cur_e = sections[0]
        for s, e in sections[1:] + [(n, n)]:
            if e - cur_s <= size and s < n:
                cur_e = e              # склеиваем следующий пункт
                continue
            if cur_e - cur_s <= size:
                chunks.append(make_chunk(name, d, cur_s, cur_e))
            else:                      # длинный пункт — окном внутри пункта
                sub = {"text": text[cur_s:cur_e], "page_starts": [0]}
                for c in chunk_fixed({name: sub}, size, overlap):
                    chunks.append(make_chunk(name, d, cur_s + c["start"], cur_s + c["end"]))
            cur_s, cur_e = s, e
    return [c for c in chunks if c["text"].strip()]


CHUNKERS = {"fixed": chunk_fixed, "sections": chunk_sections}
