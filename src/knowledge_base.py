"""Этап 8. База знаний чата: папка kb/ с документами .txt (страницы разделены символом \\f).

Почему отдельная папка: docs/ — данные экспериментов этапов 1–7 (вопросы и цитаты ссылаются на эти
файлы), их менять нельзя. При первом запуске чата kb/ заполняется копией docs/, дальше админ-панель
меняет только kb/. kb/ в .gitignore.

Удалённые и заменённые версии не стираются, а переносятся в kb_trash/ (с датой в имени) — ошибку
можно исправить вручную. Все изменения записываются в kb_trash/changes.jsonl.
"""
import json
import re
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KB = ROOT / "kb"
MAX_BYTES = 30 * 1024 * 1024
BAD_CHARS = re.compile(r'[\\/:*?"<>|\x00-\x1f]')


class KBError(ValueError):
    """Ошибка, которую можно показать администратору как есть."""


def init_kb(kb=KB, source=ROOT / "docs"):
    """Первый запуск: kb/ = копия docs/."""
    if not kb.exists():
        kb.mkdir(parents=True)
        for f in sorted(source.glob("*.txt")):
            shutil.copy2(f, kb / f.name)
    return kb


def safe_name(filename):
    """Имя файла из браузера → имя .txt в kb/. Без папок и запрещённых в Windows символов."""
    name = Path(str(filename).replace("\\", "/")).name.strip()
    stem, ext = Path(name).stem.strip(" ."), Path(name).suffix.lower()
    if ext not in (".txt", ".pdf"):
        raise KBError("Можно загрузить только .txt (страницы разделены символом \\f) или .pdf с текстовым слоем")
    if not stem or BAD_CHARS.search(stem) or len(stem) > 150:
        raise KBError(f"Недопустимое имя файла: {name!r}")
    return stem + ".txt", ext


def extract_text(data, ext):
    """Байты файла → текст, страницы через \\f."""
    if ext == ".pdf":
        try:
            import fitz  # PyMuPDF
        except ImportError:
            raise KBError("Для PDF нужен PyMuPDF: .venv\\Scripts\\pip install pymupdf — или загрузите .txt") from None
        with fitz.open(stream=data, filetype="pdf") as pdf:
            return "\f".join(page.get_text() for page in pdf)
    for enc in ("utf-8-sig", "cp1251"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    raise KBError("Не удалось прочитать текст: сохраните файл в кодировке UTF-8")


def check_text(text):
    """Предупреждения о качестве текста (сканы без OCR, пустые страницы)."""
    pages = text.split("\f")
    if len(text.strip()) < 200:
        raise KBError("В файле почти нет текста. Возможно, это скан — нужен OCR (распознавание текста)")
    empty = sum(len(p.strip()) < 30 for p in pages)
    warnings = []
    if empty > len(pages) / 3:
        warnings.append(f"{empty} из {len(pages)} страниц почти пустые — возможно, часть документа отсканирована")
    return warnings


def list_docs(kb=KB):
    out = []
    for f in sorted(kb.glob("*.txt")):
        text = f.read_text(encoding="utf-8")
        out.append({"name": f.name, "pages": text.count("\f") + 1, "chars": len(text),
                    "modified": time.strftime("%Y-%m-%d %H:%M", time.localtime(f.stat().st_mtime))})
    return out


def trash_dir(kb):
    return kb.with_name(kb.name + "_trash")  # kb/ → kb_trash/


def _to_trash(path, action):
    trash = trash_dir(path.parent)
    trash.mkdir(exist_ok=True)
    dst = trash / f"{time.strftime('%Y%m%d-%H%M%S')}_{action}_{path.name}"
    shutil.move(str(path), dst)
    return dst.name


def log(action, name, kb=KB, **extra):
    trash = trash_dir(kb)
    trash.mkdir(exist_ok=True)
    rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "action": action, "doc": name, **extra}
    with (trash / "changes.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def read_log(kb=KB, n=30):
    p = trash_dir(kb) / "changes.jsonl"
    if not p.exists():
        return []
    lines = p.read_text(encoding="utf-8").splitlines()[-n:]
    return [json.loads(x) for x in reversed(lines)]


def save_doc(filename, data, kb=KB):
    """Добавить новый или заменить существующий документ. Возвращает (имя, действие, предупреждения)."""
    if len(data) > MAX_BYTES:
        raise KBError(f"Файл больше {MAX_BYTES // 1024 // 1024} МБ")
    name, ext = safe_name(filename)
    text = extract_text(data, ext).replace("\r\n", "\n")
    warnings = check_text(text)
    path = kb / name
    action = "update" if path.exists() else "add"
    backup = _to_trash(path, "old") if action == "update" else None
    path.write_text(text, encoding="utf-8")
    return name, action, warnings, backup


def delete_doc(name, kb=KB):
    path = kb / Path(name).name
    if path.suffix != ".txt" or not path.is_file():
        raise KBError(f"Документ не найден: {name}")
    if len(list(kb.glob("*.txt"))) <= 1:
        raise KBError("Нельзя удалить последний документ базы знаний")
    return _to_trash(path, "deleted")
