"""Проверка конвейера этапа 8 на ЗАГЛУШКАХ (без моделей и Ollama): tests/fixtures/docs,
поиск-заглушка и LLM-заглушка. В результаты не входит.
    .venv\\Scripts\\python -m tests.test_assistant
"""
from pathlib import Path

from src.assistant import Assistant, cited_numbers, is_refusal
from src.chunking import chunk_fixed, load_docs

FIX = Path(__file__).resolve().parent / "fixtures" / "docs"


def make(answer):
    docs = load_docs(FIX)
    chunks = chunk_fixed(docs, 120, 20)
    seen = {}

    def llm(messages):
        seen["messages"] = messages
        return answer

    return Assistant(chunks, docs, lambda q, k: list(range(min(k, len(chunks)))), llm), seen


def test_helpers():
    assert cited_numbers("Факт [2]. Ещё [1, 3] и [1][4], мусор [9].") == [1, 2, 3, 4]
    assert is_refusal("Информация не найдена в доступных источниках.")
    assert is_refusal("Қолжетімді дереккөздерде ақпарат табылмады.")
    assert not is_refusal("Ответ [1]. Информация не найдена в доступных источниках.")  # ответ + отказ
    assert not is_refusal("Ответ без ссылок.")


def test_answer_with_sources():
    a, seen = make("ЗАГЛУШКА ответа [2].")
    r = a.ask("ЗАГЛУШКА вопрос", "ru")
    assert r["cited"] == [2] and not r["refusal"]
    assert len(r["sources"]) == 5 and [s["n"] for s in r["sources"]] == [1, 2, 3, 4, 5]
    assert [s["cited"] for s in r["sources"]] == [False, True, False, False, False]
    assert all(s["page"] >= 1 and s["page_end"] >= s["page"] for s in r["sources"])
    assert "на русском языке" in seen["messages"][0]["content"]  # тот же промпт SYSTEM, что на этапе 6


def test_auto_lang_and_refusal():
    a, seen = make("Қолжетімді дереккөздерде ақпарат табылмады.")
    r = a.ask("Бұл қандай құжат?")  # «auto»: есть буква қ → kk
    assert r["lang"] == "kk" and r["refusal"] and r["cited"] == []
    assert "на казахском языке" in seen["messages"][0]["content"]
    assert a.ask("What is it?")["lang"] == "en"


def test_page_text():
    a, _ = make("x")
    doc = a.chunks[0]["doc"]
    c = a.chunks[1]
    p = a.page_text(doc, c["page"], c["start"], c["end"])
    assert p["text"].startswith(("ТЕСТОВАЯ ЗАГЛУШКА", "ТЕСТІЛІК ЖАЛҒАН"))
    assert p["text"][p["mark"][0]:p["mark"][1]] == c["text"]  # подсвечивается ровно фрагмент
    assert a.page_text(doc, 0) is None and a.page_text("../../.env", 1) is None


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
