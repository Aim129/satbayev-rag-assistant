"""Проверка конвейера и админ-панели этапа 8 на ЗАГЛУШКАХ (без моделей и Ollama): tests/fixtures/docs,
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


# ---------- админ-панель: база знаний во временной папке, индекс-заглушка ----------
class StubIndex:
    """ЗАГЛУШКА вместо DenseRetriever: «эмбеддинг» — хэш текста, считает, сколько фрагментов закодировано."""

    def __init__(self, chunks):
        self.chunks, self.encoded, self.saved = chunks, 0, 0
        self.emb = self.encode_passages([c["text"] for c in chunks])
        self.encoded = 0

    def encode_passages(self, texts):
        import numpy as np
        self.encoded += len(texts)
        return np.array([[hash(t) % 997, len(t)] for t in texts], dtype=np.float32)

    def save_cache(self):
        self.saved += 1
        return None


def test_admin_add_update_delete():
    import shutil
    import tempfile

    import numpy as np

    from src import knowledge_base as kbm

    tmp = Path(tempfile.mkdtemp())
    try:
        kb = kbm.init_kb(tmp / "kb", FIX)
        docs = load_docs(kb)
        chunks = chunk_fixed(docs, 500, 100)
        idx = StubIndex(chunks)
        a = Assistant(chunks, docs, None, None, index=idx, kb_dir=kb)
        n0 = len(chunks)

        # добавить: кодируются только фрагменты нового документа
        text = "ЗАГЛУШКА новый документ. " * 40 + "\f" + "Вторая страница заглушки. " * 30
        name, action, warn, backup = kbm.save_doc("C:\\fake\\new doc.txt", text.encode("cp1251"), kb)
        assert (name, action, backup) == ("new doc.txt", "add", None) and warn == []
        st = a.reindex()
        assert st["encoded"] == a.doc_chunks()["new doc.txt"] and len(a.chunks) == n0 + st["encoded"]
        full = StubIndex(chunk_fixed(load_docs(kb), 500, 100))
        assert np.array_equal(idx.emb, full.emb)  # то же, что полный пересчёт
        assert a.page_text("new doc.txt", 2)["text"].startswith("Вторая страница")

        # обновить: старая версия в корзине
        name, action, _, backup = kbm.save_doc("new doc.txt", ("ЗАГЛУШКА версия 2. " * 30).encode(), kb)
        assert action == "update" and (tmp / "kb_trash" / backup).exists()
        assert a.reindex()["encoded"] == a.doc_chunks()["new doc.txt"]

        # удалить: ничего не кодируется, фрагменты документа исчезают
        kbm.delete_doc("new doc.txt", kb)
        assert a.reindex()["encoded"] == 0 and len(a.chunks) == n0 and "new doc.txt" not in a.doc_chunks()
        assert a.page_text("new doc.txt", 1) is None

        # ошибки
        for bad, data in [("../x.txt", b"a" * 300), ("x.docx", b"a" * 300), ("a?.txt", b"a" * 300),
                          ("short.txt", b"tiny")]:
            try:
                n = kbm.save_doc(bad, data, kb)[0]
                assert bad == "../x.txt" and n == "x.txt"  # путь отбрасывается, остаётся имя
                (kb / n).unlink()
            except kbm.KBError:
                pass
        try:
            kbm.delete_doc("../../.env", kb)
            raise AssertionError("удалился файл вне kb/")
        except kbm.KBError:
            pass
        assert [r["action"] for r in kbm.read_log(kb)] == []  # журнал пишет сервер, не save_doc
        kbm.log("add", "x.txt", kb, chunks=1, encoded=1, seconds=0.1, backup=None)
        assert kbm.read_log(kb)[0]["doc"] == "x.txt"
    finally:
        shutil.rmtree(tmp)


def test_kk_language_fix():
    from src.lang_fix import (KK_TAIL, RU_SHARE_MAX, check_translation, join_sentences, ru_share,
                              ru_terms_left, split_sentences)

    # ответы qwen3 из чата на ноутбуке (07.12.2026) и из этапа 6
    mixed = ("Магистратураны бітіру үшін магистрантың освоить не менее 120 академических кредиттері қажет [1]. "
             "Бұл қажеттілік научно-педагогической магистратуры және профильной магистратуры үшін бар [2].")
    russian = "Эдвайзер — преподаватель, выполняющий функции академического наставника обучающегося [1]."
    kazakh = "Емтихан сессиясы 04.05.2026 — 23.05.2026 жылдарында басталады [2]."
    assert ru_share(mixed) > RU_SHARE_MAX and ru_share(russian) > 0.3
    assert ru_share(kazakh) == 0 and ru_share("Қолжетімді дереккөздерде ақпарат табылмады.") == 0
    assert ru_terms_left("Оценка «W» — пәннен бас тарту, медицинская справка керек") == ["оценка", "медицинская", "справка"]
    assert ru_terms_left(kazakh) == []

    # ссылки [n] отделяются от предложений и возвращаются на место
    ru = "Нужен документ о высшем образовании [1]. GPA не ниже 3,5 [2], [3]. До 25.08.2026 г. включительно."
    assert [c for _, c in split_sentences(ru)] == ["[1]", "[2], [3]", ""]
    assert join_sentences(split_sentences(ru)) == ru
    # проверка смысла (переводы — ЗАГЛУШКИ, написаны для теста)
    assert check_translation(ru, "Жоғары білім туралы құжат керек [1]. GPA кемінде 3.5 [2], [3]. 25.08.2026 дейін.") == {}
    bad = check_translation(ru, "Орта білім туралы құжат керек [1]. GPA 3.5 [2]. 26.08.2026 дейін.")
    assert set(bad) == {"numbers", "cites", "terms"}
    assert "direction" in check_translation("Не более 35 кредитов [1].", "Кемінде 35 кредит [1].")

    calls = []

    def run(replies, lang="kk", translator=None):
        calls.clear()
        it = iter(replies)
        a, _ = make("")
        a.llm = lambda m: (calls.append(m), next(it))[1]
        a.translator = translator
        return a.ask("Эдвайзер деген кім?", lang)

    # --- без переводчика: правило языка → автоперевод своей моделью → точечная замена терминов
    r = run([russian, "Эдвайзер — білім алушының академиялық тәлімгері қызметін атқаратын оқытушы [1]."])
    assert r["lang_fix"]["translated"] and r["cited"] == [1] and "тәлімгері" in r["answer"]
    assert KK_TAIL in calls[0][-1]["content"] and len(calls) == 2
    # перевод потерял ссылку [1] → исходный ответ; точечная правка изменила число → тоже отклонена
    r = run([russian, "Эдвайзер — білім алушының академиялық тәлімгері.", "Эдвайзер 2 [1]."])
    assert not r["lang_fix"]["translated"] and r["answer"] == russian and r["lang_fix"]["postedit_ok"] is False
    # казахский ответ без русских терминов → второй вызов не нужен
    r = run([kazakh])
    assert not r["lang_fix"]["translated"] and len(calls) == 1
    # точечная правка: «оценка» → «баға», остальное не меняется
    r = run(["Оценка «W» пәннен бас тартуды білдіреді [4].", "Баға «W» пәннен бас тартуды білдіреді [4]."])
    assert r["answer"].startswith("Баға") and r["lang_fix"]["postedit_ok"]
    # ru-вопрос: промпт без изменений, проверки нет
    r = run(["Ответ [1]."], "ru")
    assert r["lang_fix"] is None and KK_TAIL not in calls[0][-1]["content"]

    # --- с переводчиком (ЗАГЛУШКА): qwen3 пишет по-русски, переводчик переводит по предложениям
    good = lambda ru: "Эдвайзер — білім алушының академиялық тәлімгері болып табылатын оқытушы [1]."  # noqa: E731
    r = run([russian], translator=good)
    assert "на русском языке" in calls[0][0]["content"] and len(calls) == 1
    assert r["lang_fix"]["mode"] == "pivot" and r["lang_fix"]["draft_ru"] == russian and r["cited"] == [1]
    # перевод потерял ссылку → не показываем, запасной путь (прямой kk-ответ)
    r = run([russian, kazakh], translator=lambda ru: "Эдвайзер — оқытушы.")
    assert r["lang_fix"]["mode"] == "pivot→direct" and r["answer"] == kazakh
    # отказ → вопрос переписывается по-русски → вторая попытка; снова отказ → казахская фраза отказа
    refuse = "Информация не найдена в доступных источниках."
    r = run([refuse, "Кто такой эдвайзер?", refuse], translator=good)
    assert r["refusal"] and r["answer"] == "Қолжетімді дереккөздерде ақпарат табылмады."
    assert calls[1][-1]["content"] == "Эдвайзер деген кім?" and "Вопрос: Кто такой эдвайзер?" in calls[2][-1]["content"]
    assert r["lang_fix"]["retry"]["refusal"]
    # вторая попытка ответила → её черновик переводится
    r = run([refuse, "Кто такой эдвайзер?", russian], translator=good)
    assert not r["refusal"] and r["cited"] == [1] and r["lang_fix"]["draft_ru"] == russian
    # без переводчика: тот же повтор через прямой kk-ответ
    r = run(["Қолжетімді дереккөздерде ақпарат табылмады.", "Кто такой эдвайзер?", kazakh])
    assert not r["refusal"] and r["answer"] == kazakh and not r["lang_fix"]["retry"]["refusal"]

    # язык вопроса: казахский без казахских букв и смесь слов — kk; русский и английский — без изменений
    from src.lang_fix import detect_question_lang, to_plain
    assert detect_question_lang("академический демалыс калай алады") == "kk"
    assert detect_question_lang(to_plain("Емтихан сессиясы қашан басталады?")) == "kk"
    assert detect_question_lang("Как получить академический отпуск?") == "ru"
    assert detect_question_lang("How to take an academic leave?") == "en"
    # черновик уже казахский → переводчик не вызывается
    kk_draft = "Күзгі семестрде FX бағасын қайта тапсыру кезеңі 04.01.2027 – 08.01.2027 [2]."
    r = run([kk_draft], translator=lambda ru: 1 / 0)
    assert r["answer"] == kk_draft and not r["lang_fix"]["translated"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
