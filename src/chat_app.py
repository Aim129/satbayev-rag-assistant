"""Этап 8. Чат в браузере: ответ ассистента и источники (документ, страница, текст фрагмента).

Только локально (127.0.0.1), без новых библиотек — стандартный http.server + одна HTML-страница.
    $env:HF_HUB_OFFLINE="1"; .venv\\Scripts\\python -m src.chat_app
    → открыть http://127.0.0.1:8000
Ollama должна быть запущена (модель qwen3:4b-instruct-2507-q4_K_M).

API:
    POST /api/ask   {"question": "...", "lang": "auto|kk|ru|en"} → ответ и 5 фрагментов
    GET  /api/page?doc=<файл>&page=<N>[&start=&end=]           → текст страницы и что подсветить
    GET  /api/info                                               → конфигурация
Админ-панель (http://127.0.0.1:8000/admin), документы базы знаний kb/ (см. src/knowledge_base.py):
    GET    /api/admin/docs              → список документов и журнал изменений
    PUT    /api/admin/docs?name=<файл>  → добавить или заменить (тело запроса — файл .txt или .pdf)
    DELETE /api/admin/docs?name=<файл>  → удалить (файл переносится в kb_trash/)
    Пароль — ADMIN_PASSWORD в .env (заголовок X-Admin-Password); пусто — без пароля.
"""
import argparse
import hmac
import json
import os
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from src import knowledge_base as kbm

WEB = Path(__file__).resolve().parent / "web"
HTML, ADMIN_HTML = WEB / "chat.html", WEB / "admin.html"
MAX_QUESTION = 1000


def make_handler(assistant, admin_password=""):
    lock = threading.Lock()  # модели и индекс — по одному запросу за раз (вопрос или изменение базы)
    kb = assistant.kb_dir

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, body, ctype="application/json; charset=utf-8"):
            data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):  # noqa: N802
            url = urlparse(self.path)
            if url.path in ("/", "/index.html"):
                return self._send(200, HTML.read_bytes(), "text/html; charset=utf-8")
            if url.path == "/api/info":
                return self._send(200, assistant.config)
            if url.path == "/admin":
                return self._send(200, ADMIN_HTML.read_bytes(), "text/html; charset=utf-8")
            if url.path == "/api/admin/docs":
                if not self._admin_ok():
                    return self._send(401, {"error": "Нужен пароль администратора"})
                n = assistant.doc_chunks()
                docs = [{**d, "chunks": n.get(d["name"], 0)} for d in kbm.list_docs(kb)]
                return self._send(200, {"docs": docs, "log": kbm.read_log(kb), "kb": str(kb),
                                        "n_chunks": len(assistant.chunks)})
            if url.path == "/api/page":
                q = parse_qs(url.query)
                try:
                    page = int(q.get("page", ["0"])[0])
                    start, end = (int(q[x][0]) if x in q else None for x in ("start", "end"))
                except ValueError:
                    page, start, end = 0, None, None
                res = assistant.page_text(q.get("doc", [""])[0], page, start, end)  # только документы из docs/
                return self._send(200, res) if res else self._send(404, {"error": "Страница не найдена"})
            self._send(404, {"error": "Не найдено"})

        def do_POST(self):  # noqa: N802
            if urlparse(self.path).path != "/api/ask":
                return self._send(404, {"error": "Не найдено"})
            try:
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                question = str(body.get("question", "")).strip()[:MAX_QUESTION]
                lang = str(body.get("lang", "auto"))
            except (ValueError, json.JSONDecodeError):
                return self._send(400, {"error": "Неверный запрос"})
            if not question:
                return self._send(400, {"error": "Пустой вопрос"})
            try:
                with lock:
                    res = assistant.ask(question, lang)
            except Exception as e:  # noqa: BLE001 — показываем причину в чате (например, Ollama не запущена)
                traceback.print_exc()
                return self._send(500, {"error": f"{type(e).__name__}: {e}"})
            print(f"[{res['lang']}] {question[:60]!r} → поиск {res['search_ms']} мс, ответ {res['llm_s']} с")
            self._send(200, res)

        # ---------- админ-панель ----------
        def _admin_ok(self):
            if not admin_password:
                return True
            return hmac.compare_digest(self.headers.get("X-Admin-Password", ""), admin_password)

        def _admin_change(self, method):
            url = urlparse(self.path)
            if url.path != "/api/admin/docs":
                return self._send(404, {"error": "Не найдено"})
            if not self._admin_ok():
                return self._send(401, {"error": "Нужен пароль администратора"})
            name = parse_qs(url.query).get("name", [""])[0]
            try:
                n = int(self.headers.get("Content-Length", 0))
                data = self.rfile.read(n) if n else b""
                with lock:
                    if method == "PUT":
                        name, action, warnings, backup = kbm.save_doc(name, data, kb)
                    else:
                        action, warnings, backup = "delete", [], kbm.delete_doc(name, kb)
                    stats = assistant.reindex()  # эмбеддинги — только для новых фрагментов
                    kbm.log(action, name, kb, chunks=assistant.doc_chunks().get(name, 0),
                            encoded=stats["encoded"], seconds=stats["seconds"], backup=backup)
            except kbm.KBError as e:
                return self._send(400, {"error": str(e)})
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                return self._send(500, {"error": f"{type(e).__name__}: {e}"})
            print(f"[admin] {action} {name}: новых фрагментов {stats['encoded']}, {stats['seconds']} с")
            self._send(200, {"doc": name, "action": action, "warnings": warnings, "backup": backup, **stats})

        def do_PUT(self):  # noqa: N802
            self._admin_change("PUT")

        def do_DELETE(self):  # noqa: N802
            self._admin_change("DELETE")

        def log_message(self, fmt, *args):  # без строки в консоли на каждый запрос
            pass

    return Handler


def serve(assistant, host="127.0.0.1", port=8000, admin_password=""):
    httpd = ThreadingHTTPServer((host, port), make_handler(assistant, admin_password))
    print(f"Чат: http://{host}:{port}   админ-панель: http://{host}:{port}/admin  (Ctrl+C — остановить)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--embed-device", default="cpu", choices=["cpu", "cuda"],
                    help="где кодировать вопрос (cuda — только если LLM помещается рядом)")
    a = ap.parse_args()

    from dotenv import load_dotenv

    from src.assistant import Assistant
    load_dotenv(kbm.ROOT / ".env")
    kb = kbm.init_kb()  # первый запуск: kb/ = копия docs/
    print(f"Загрузка BGE-M3 и фрагментов ({kb})...")
    assistant = Assistant.load(embed_device=a.embed_device, kb_dir=kb)
    print("Прогрев LLM...")
    try:
        assistant.warmup()
    except Exception as e:  # noqa: BLE001
        print(f"LLM не отвечает ({e}). Проверьте, что Ollama запущена: ollama list")
    password = os.environ.get("ADMIN_PASSWORD", "")
    if not password:
        print("ADMIN_PASSWORD в .env не задан — админ-панель без пароля (доступна только с этого компьютера)")
    serve(assistant, port=a.port, admin_password=password)


if __name__ == "__main__":
    main()
