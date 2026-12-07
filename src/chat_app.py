"""Этап 8. Чат в браузере: ответ ассистента и источники (документ, страница, текст фрагмента).

Только локально (127.0.0.1), без новых библиотек — стандартный http.server + одна HTML-страница.
    $env:HF_HUB_OFFLINE="1"; .venv\\Scripts\\python -m src.chat_app
    → открыть http://127.0.0.1:8000
Ollama должна быть запущена (модель qwen3:4b-instruct-2507-q4_K_M).

API:
    POST /api/ask   {"question": "...", "lang": "auto|kk|ru|en"} → ответ и 5 фрагментов
    GET  /api/page?doc=<файл>&page=<N>[&start=&end=]           → текст страницы и что подсветить
    GET  /api/info                                               → конфигурация
"""
import argparse
import json
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HTML = Path(__file__).resolve().parent / "web" / "chat.html"
MAX_QUESTION = 1000


def make_handler(assistant):
    lock = threading.Lock()  # модели обрабатывают по одному вопросу за раз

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

        def log_message(self, fmt, *args):  # без строки в консоли на каждый запрос
            pass

    return Handler


def serve(assistant, host="127.0.0.1", port=8000):
    httpd = ThreadingHTTPServer((host, port), make_handler(assistant))
    print(f"Чат: http://{host}:{port}  (Ctrl+C — остановить)")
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

    from src.assistant import Assistant
    print("Загрузка BGE-M3 и фрагментов...")
    assistant = Assistant.load(embed_device=a.embed_device)
    print("Прогрев LLM...")
    try:
        assistant.warmup()
    except Exception as e:  # noqa: BLE001
        print(f"LLM не отвечает ({e}). Проверьте, что Ollama запущена: ollama list")
    serve(assistant, port=a.port)


if __name__ == "__main__":
    main()
