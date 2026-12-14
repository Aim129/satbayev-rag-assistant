"""Этап 8 (только чат). Казахские ответы с русскими словами и фразами.

Почему так происходит: 93% текста документов — на русском, а qwen3:4b плохо знает казахский.
Модель копирует термины и целые фразы из русских фрагментов («освоить не менее 120 академических
кредиттері») или отвечает по-русски целиком. На этапе 6 (dev, 30 kk-вопросов, вариант rp11)
6 ответов были по-русски, ещё ~6 — смесь; изменение промпта (SYSTEM_V2, этап 6б) это не исправило.

Что делаем в чате (результаты этапов 6–7 не меняются — там промпт прежний):
1. Для kk-вопросов в конец сообщения добавляется строгое правило языка (KK_TAIL).
2. Ответ проверяется: доля «русских» слов ru_share(). Если она выше порога, тот же qwen3 получает
   вторую задачу — перевести свой ответ на казахский, сохранив числа, даты и ссылки [n].
   Перевести готовый короткий текст 4B-модели проще, чем сразу отвечать на другом языке.
   Перевод принимается, только если русских слов стало меньше и ссылки [n] не потерялись.

Порог RU_SHARE_MAX = 0.1 подобран на ответах этапа 6 (dev): «чистые» kk-ответы — 0.00–0.03,
русские ответы на ru-вопросы — 0.20–0.68, все kk-ответы с lang_ok=0 — 0.28 и выше.
Проверка «до / после» на dev: python -m src.assistant langcheck (нужна Ollama).
"""
import re

KK_LETTERS = set("әғқңөұүһі")
# Служебные слова, которые есть в русском и почти не встречаются в казахском тексте.
# «не» не включено: по-казахски это «что».
RU_WORDS = set("""и в во на с со по из к ко о об обо для что это или при от до за как также если чем
который которая которое которые является являются может могут должен должны быть был была были
менее более только между через после перед без под над""".split())
# Русские окончания; у казахских слов таких окончаний практически нет.
RU_ENDINGS = ("ого", "его", "ому", "ему", "ыми", "ими", "ых", "их", "ой", "ей", "ий", "ый", "ая", "яя",
              "ое", "ее", "ую", "юю", "ется", "ются", "ить", "ать", "ять", "еть", "ение", "ения",
              "ости", "ться", "ция", "ции", "ний")
CYR_WORD = re.compile(r"[а-яёәғқңөұүһі]+")
RU_SHARE_MAX = 0.1

KK_TAIL = ("Жауапты тек қазақ тілінде жаз. Фрагменттердегі орысша сөздер мен сөйлемдерді көшірме — "
           "оларды қазақ тіліне аудар. (Отвечай только на казахском языке; русские слова и фразы "
           "из фрагментов переводи на казахский.)")

TRANSLATE_SYSTEM = """Сен — аудармашысың. Берілген мәтінді толығымен қазақ тіліне аудар.
Ережелер:
1. Мағынасын өзгертпе, жаңа ақпарат қоспа, ештеңені алып тастама.
2. Сандарды, күндерді, пайыздарды, [1] сияқты сілтемелерді және латынша атауларды (FX, GPA, Minor) өзгеріссіз қалдыр.
3. Тек аударманың өзін жаз, түсініктеме берме.
(Переведи текст полностью на казахский язык. Смысл не меняй, ничего не добавляй и не убирай. Числа, даты, проценты, ссылки вида [1] и латинские названия оставь как есть. Пиши только перевод.)"""


def ru_share(text):
    """Доля «русских» слов среди кириллических слов ответа (ссылки [n] не считаются).
    Русское слово: без казахских букв и (служебное слово или русское окончание)."""
    text = re.sub(r"\[[\d,\s]+\]", " ", text.lower())
    words = [w for w in CYR_WORD.findall(text) if len(w) > 1 or w in RU_WORDS]
    if not words:
        return 0.0
    ru = [w for w in words if not (set(w) & KK_LETTERS) and (w in RU_WORDS or w.endswith(RU_ENDINGS))]
    return len(ru) / len(words)


def with_kk_rule(messages):
    """Строгое правило языка в конце сообщения пользователя (только для kk-вопросов)."""
    msgs = [dict(m) for m in messages]
    msgs[-1]["content"] += "\n\n" + KK_TAIL
    return msgs


def translate_messages(answer):
    return [{"role": "system", "content": TRANSLATE_SYSTEM}, {"role": "user", "content": answer}]


# ---------- Шаг 2 (07.12): словарь терминов, перевод через русский черновик, проверка смысла ----------
# Подробности и замеры: src/kk_lang_exp.py, results/stage8_kk_lang_dev.md.
import json  # noqa: E402
from functools import lru_cache  # noqa: E402
from pathlib import Path  # noqa: E402

GLOSSARY_PATH = Path(__file__).resolve().parents[1] / "data" / "glossary_ru_kk.json"


@lru_cache(maxsize=1)
def glossary():
    terms = json.loads(GLOSSARY_PATH.read_text(encoding="utf-8"))["terms"]
    for t in terms:
        t["re"] = re.compile(t["pattern"])
    return terms


def glossary_hits(text, limit=20):
    """Термины словаря, русская форма которых есть в тексте (фрагментах или черновике)."""
    low = text.lower()
    return [t for t in glossary() if t["re"].search(low)][:limit]


def glossary_block(terms):
    if not terms:
        return ""
    lines = "\n".join(f"- {t['ru']} → {t['kk']}" for t in terms)
    return ("Терминдер сөздігі (орысша → қазақша), осы аудармаларды қолдан:\n" + lines +
            "\n(Словарь терминов: используй эти казахские термины.)")


def with_glossary(messages, chunks_text):
    """Правило языка (KK_TAIL) + термины словаря, найденные во фрагментах."""
    msgs = with_kk_rule(messages)
    block = glossary_block(glossary_hits(chunks_text))
    if block:
        msgs[-1]["content"] += "\n\n" + block
    return msgs


# --- что должно сохраниться при переводе ---
CITE = re.compile(r"\[\d+(?:\s*,\s*\d+)*\](?:\s*,?\s*\[\d+(?:\s*,\s*\d+)*\])*")
NUM = re.compile(r"\d+(?:[.,:]\d+)*")
LATIN = re.compile(r"\b[A-Za-z][A-Za-z/+&-]*[A-Za-z]\b|\b[A-Z]\b")


def numbers(text):
    """Числа, даты, проценты (без ссылок [n]); 3,5 и 3.5 считаются одним числом."""
    return sorted(n.replace(",", ".") for n in NUM.findall(CITE.sub(" ", text)))


def latin(text):
    return sorted(set(w.lower() for w in LATIN.findall(text)))


def ru_terms_left(text):
    """Русские слова в казахском ответе, для которых в словаре есть казахский термин
    («оценка», «дисциплину», «письменные работы»…). Слова с казахскими буквами и термины,
    одинаковые в обоих языках (проректор, кредит, магистратура), не считаются. Главная метрика задачи."""
    low = text.lower()
    toks = [(m.start(), m.end(), m.group(0)) for m in CYR_WORD.finditer(low)]
    found = {}
    for t in glossary():
        same = {w.lower() for w in re.findall(r"[^\s/()]+", t["kk"])}
        for m in t["re"].finditer(low):
            for a, b, w in toks:
                if a < m.end() and b > m.start() and not (set(w) & KK_LETTERS) and w not in same:
                    found[a] = w
    return [found[a] for a in sorted(found)]


def check_translation(ru, kk, k=5):
    """Проверка смысла перевода ru → kk без второй модели. Возвращает словарь проблем (пустой — ок).
    - числа, даты, проценты: тот же набор;
    - ссылки [n]: тот же набор;
    - латинские слова (FX, GPA, Minor, Add/Drop): не потеряны;
    - термины словаря: если русский термин был в черновике, его казахская основа должна быть в переводе
      (ловит «высшее образование → орта білім»: нет основы «жоғары»);
    - доля русских слов не выше порога."""
    from src.assistant import cited_numbers
    p = {}
    if numbers(ru) != numbers(kk):
        p["numbers"] = {"ru": numbers(ru), "kk": numbers(kk)}
    if cited_numbers(ru, k) != cited_numbers(kk, k):
        p["cites"] = {"ru": cited_numbers(ru, k), "kk": cited_numbers(kk, k)}
    lost = [w for w in latin(ru) if w not in kk.lower()]
    if lost:
        p["latin"] = lost
    low = kk.lower()
    miss = [t["kk"] for t in glossary_hits(ru, limit=100) if t["kk_check"] and t["kk_check"].lower() not in low]
    if miss:
        p["terms"] = miss
    # направление ограничения: «не более» нельзя перевести как «кемінде» (= не менее) — так было в q032
    r = ru.lower()
    if "кемінде" in low and re.search(r"не более|не выше|не свыше|\bдо \d", r) and not re.search(r"не менее|не ниже|минимум", r):
        p["direction"] = "«не более» → «кемінде»"
    s = ru_share(kk)
    if s > RU_SHARE_MAX:
        p["ru_share"] = round(s, 2)
    return p


POSTEDIT_SYSTEM = """Сен — редакторсың. Мәтіндегі берілген орысша сөздерді ғана көрсетілген қазақша терминдерге ауыстыр,
қазақ тілінің жалғауларын дұрыс қос. Қалған мәтінді, сандарды, күндерді және [1] сияқты сілтемелерді өзгертпе,
ештеңе қоспа және алып тастама. Тек түзетілген мәтінді жаз.
(Замени в тексте только указанные русские слова на казахские термины с правильными окончаниями.
Остальной текст, числа, даты и ссылки [n] не меняй, ничего не добавляй и не убирай. Пиши только исправленный текст.)"""


def postedit_messages(kk, words):
    """Точечная правка: только русские слова, найденные словарём, и их казахские термины."""
    low = kk.lower()
    terms = [t for t in glossary() if t["re"].search(low)]
    pairs = "\n".join(f"- {t['ru']} → {t['kk']}" for t in terms)
    user = (f"Ауыстыратын сөздер (заменить): {', '.join(dict.fromkeys(words))}\nТерминдер:\n{pairs}"
            f"\n\nМәтін:\n{kk}")
    return [{"role": "system", "content": POSTEDIT_SYSTEM}, {"role": "user", "content": user}]


def postedit_ok(before, after, k=5):
    """Правку принимаем, только если смысл не мог поменяться: те же числа и ссылки, длина почти та же,
    русских терминов стало меньше."""
    from src.assistant import cited_numbers
    return (bool(after) and numbers(before) == numbers(after)
            and cited_numbers(before, k) == cited_numbers(after, k)
            and 0.8 <= len(after) / max(len(before), 1) <= 1.25
            and len(ru_terms_left(after)) < len(ru_terms_left(before)))


def split_sentences(text):
    """Делим русский черновик на предложения; ссылки [n] отделяем, чтобы переводчик их не трогал.
    Возвращает [(предложение без ссылок, ссылки в конце)]. Точки в датах и сокращениях не режут."""
    parts = re.split(r"(?<=[.!?])\s+(?=[А-ЯЁA-Z0-9«(\"-])", text.strip())
    out = []
    for s in parts:
        cites = " ".join(m.group(0) for m in CITE.finditer(s))
        body = CITE.sub("", s)
        body = re.sub(r"\s+([.,;:!?])", r"\1", body)
        body = re.sub(r"\s{2,}", " ", body).strip()
        if body:
            out.append((body, cites))
    return out


def join_sentences(pairs):
    """Собираем переведённые предложения обратно, ссылки ставим перед конечной точкой."""
    res = []
    for body, cites in pairs:
        body = body.strip()
        if cites:
            end = body[-1] if body and body[-1] in ".!?" else ""
            body = (body[:-1] if end else body).rstrip() + " " + cites + (end or ".")
        res.append(body)
    return " ".join(res)


TRANSLATE_GLOSSARY_SYSTEM = TRANSLATE_SYSTEM + """
4. Терминдер сөздігі берілсе, сол терминдерді қолдан. (Если дан словарь терминов — используй его.)"""


def llm_translate_messages(ru, terms):
    block = glossary_block(terms)
    user = ru if not block else f"{block}\n\nМәтін (текст):\n{ru}"
    return [{"role": "system", "content": TRANSLATE_GLOSSARY_SYSTEM}, {"role": "user", "content": user}]


class MTTranslator:
    """Перевод ru → kk отдельной моделью-переводчиком (NLLB-семейство, например issai/tilmash).
    Работает на CPU, чтобы видеопамять оставалась для qwen3. Переводит по предложениям,
    ссылки [n] не переводятся, а ставятся обратно."""

    def __init__(self, model_id="issai/tilmash", device="cpu", num_beams=4, local_files_only=False,
                 int8=False, threads=None, protect=True):
        """int8=True — динамическое квантование Linear-слоёв в int8 (CPU), вместе с num_beams=1
        перевод ответа ускоряется примерно в 3.5 раза (замер на ноутбуке: 13 с → 3.5 с, 3 предложения).
        threads — потоков CPU (на i5-12500H быстрее всего 6)."""
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        kw = {"local_files_only": local_files_only}
        if threads:
            torch.set_num_threads(threads)
        self.tok = AutoTokenizer.from_pretrained(model_id, src_lang="rus_Cyrl", **kw)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_id, **kw).to(device).eval()
        if int8:
            self.model = torch.ao.quantization.quantize_dynamic(self.model, {torch.nn.Linear}, dtype=torch.qint8)
        self.device, self.num_beams, self.torch, self.protect = device, num_beams, torch, protect
        self.settings = {"num_beams": num_beams, "int8": int8, "threads": threads or torch.get_num_threads(),
                         "protect": protect}
        self.kk_id = self.tok.convert_tokens_to_ids("kaz_Cyrl")
        self.model_id = model_id

    def translate_sentences(self, sents):
        if not sents:
            return []
        with self.torch.inference_mode():
            enc = self.tok(sents, return_tensors="pt", padding=True, truncation=True, max_length=400).to(self.device)
            out = self.model.generate(**enc, forced_bos_token_id=self.kk_id, num_beams=self.num_beams,
                                      max_new_tokens=400)
        return self.tok.batch_decode(out, skip_special_tokens=True)

    def __call__(self, ru):
        pairs = split_sentences(ru)
        prepared = [mt_prepare(b) for b, _ in pairs] if self.protect else [(b, {}) for b, _ in pairs]
        kk = self.translate_sentences([b for b, _ in prepared])
        kk = [mt_restore(t, m) for t, (_, m) in zip(kk, prepared)]
        return join_sentences(list(zip(kk, [c for _, c in pairs])))


# --- подготовка текста для переводчика (замер на Tilmash, 08.12): ---
# 1) тире «—», «–» переводчик выбрасывает (даты «04.05.2026 — 23.05.2026» склеивались) → обычный дефис;
# 2) латинские слова (Add/Drop → «Қосу/құсу», Withdrawal → «Қалпына келтіру», Minor → «кіші бағдарлама»)
#    и сокращения (ИУП → «IEP») переводятся неверно → заменяем на метки XA1, XB2… (переводчик их не трогает),
#    после перевода возвращаем: латиница — как была, сокращения — казахские из словаря (ИУП → ЖОЖ);
# 3) «дисциплина» переводчик иногда понимает как поведение («тәртіп») → «предмет» (кроме «нарушение … дисциплины»).
ABBR_KK = {"ИУП": "ЖОЖ", "ЕНТ": "ҰБТ", "ГОГ": "МБГ", "ОВПО": "ЖЖОКБҰ", "СРО": "БӨЖ", "СРОП": "БОӨЖ",
           "ВУЗ": "ЖОО", "РУП": "ЖОЖ"}
PROTECT = re.compile(r"\b[A-Za-z][A-Za-z0-9]*(?:[/&+.-][A-Za-z0-9]+)*\b"
                     r"|\b(?:" + "|".join(sorted(ABBR_KK, key=len, reverse=True)) + r")(?:ы|ов|а|у|ом|е|ам|ах)?\b")
DISC = {"дисциплина": "предмет", "дисциплины": "предметы", "дисциплине": "предмету", "дисциплину": "предмет",
        "дисциплиной": "предметом", "дисциплин": "предметов", "дисциплинам": "предметам",
        "дисциплинами": "предметами", "дисциплинах": "предметах"}


def mt_prepare(ru):
    """Текст для переводчика и словарь меток {метка: что вернуть после перевода}."""
    marks = {}

    def keep(m):  # диапазоны дат и чисел («04.05.2026 — 23.05.2026», «3 × 15») — под метку целиком
        key = f"X{chr(65 + len(marks) % 26)}{len(marks) + 1}"
        marks[key] = m.group(0)
        return key
    num = r"\d(?:[\d.,:]*\d)?"
    ru = re.sub(num + r"\s*[—–×-]\s*" + num, keep, ru)
    ru = re.sub(r"\s*[—–]\s*", " - ", ru)
    def disc(m):
        prep, cap, rest = m.group(1) or "", m.group(2), m.group(3).lower()
        w = "предмета" if rest == "исциплины" and prep else DISC.get("д" + rest, "д" + rest)
        return prep + (w.capitalize() if cap == "Д" else w)
    ru = re.sub(r"(?<![Нн]арушени[ея] )(?<![Нн]арушени[ея] учебной )"
                r"(\b(?:с|от|для|из|без|до|у|после|вместо)\s+)?\b([Дд])(исциплин\w*)\b", disc, ru)
    def mark(m):
        w = m.group(0)
        base = re.sub(r"(ы|ов|а|у|ом|е|ам|ах)$", "", w) if w[:1].isupper() and not w[:1].isascii() else w
        key = f"X{chr(65 + len(marks) % 26)}{len(marks) + 1}"
        marks[key] = ABBR_KK.get(base.upper(), w) if not w[:1].isascii() else w
        return key
    return PROTECT.sub(mark, ru), marks


def mt_restore(kk, marks):
    for key, val in reversed(list(marks.items())):   # метка может стоять внутри другой метки
        kk = re.sub(re.escape(key) + r"(?!\d)", val, kk, flags=re.I)
    return re.sub(r"(?<=\S) {2,}(?=\S)", " — ", kk)   # выброшенное тире оставляет двойной пробел


# ---------- Казахский ответ в чате: одна функция для чата и для замера (src/kk_lang_exp.py) ----------
HARD = ("numbers", "cites", "direction")   # такие расхождения меняют смысл — перевод не показываем


def kk_share(text):
    """Доля слов с казахскими буквами: черновик qwen3 иногда уже по-казахски (вопрос был казахский)."""
    words = [w for w in CYR_WORD.findall(text.lower()) if len(w) > 2]
    return sum(bool(set(w) & KK_LETTERS) for w in words) / len(words) if words else 0.0


def postedit(llm, kk, k=5):
    """Точечная замена русских терминов (словарь); правка принимается, только если смысл не мог измениться."""
    words = ru_terms_left(kk)
    if not words:
        return kk, None
    ed = llm(postedit_messages(kk, words)).strip()
    ok = postedit_ok(kk, ed, k)
    return (ed if ok else kk), ok


# ---------- Неаккуратные вопросы (09.12): казахский без казахских букв, смесь русских и казахских слов ----------
# Пример из чата: «академический демалыс калай алады» — поиск нашёл верные фрагменты, но
# 1) язык определился как ru (нет букв ә, қ, ұ…), 2) qwen3 отказала («информация не найдена»).
PLAIN = str.maketrans("әғқңөұүһіӘҒҚҢӨҰҮҺІ", "агкноуухиАГКНОУУХИ")


def to_plain(text):
    """Казахские буквы → похожие русские (как пишут на русской раскладке): қалай → калай."""
    return text.translate(PLAIN)


# Частые казахские слова вопросов в написании без казахских букв. Список составлен из служебных и
# вопросительных слов казахского языка (не по вопросам dev); слова, совпадающие с русскими
# («не», «бар», «ким», «пан», «беру»), не включены.
KK_COMMON = """қалай қандай қанша қашан қайда қайдан қай қайсы неше нешеде неге неліктен нені неден
үшін және немесе деген дегеніміз дегеніміз туралы бойынша керек қажет болады бола болса болып
алады алуға аламын алам алу береді тапсыру тапсыруға мен менің біз біздің сіз сіздің маған
ма ме ба бе па пе жоқ мүмкін рұқсат етіледі оқу оқуға оқып демалыс сабақ сабаққа емтихан
емтиханды бағасы мерзімі жатақхана оқытушы университетте университетке""".split()
KK_PLAIN_WORDS = {to_plain(w) for w in KK_COMMON}


def detect_question_lang(text):
    """Язык вопроса в чате. Сначала как раньше (generation.detect_lang: казахские буквы, латиница);
    если вышло ru, но в вопросе есть частые казахские слова без казахских букв — kk.
    Эксперименты этапов 6–7 не меняются: там язык берётся из data/questions.csv."""
    from src.generation import detect_lang
    lang = detect_lang(text)
    if lang == "ru" and any(w in KK_PLAIN_WORDS for w in re.findall(r"[а-яё]+", text.lower())):
        return "kk"
    return lang


REWRITE_SYSTEM = """Перепиши вопрос студента грамотно на русском языке.
Вопрос может быть на казахском языке без казахских букв (калай = қалай, канша = қанша), с опечатками или со смесью русских и казахских слов.
Сохрани смысл. Ничего не добавляй и не отвечай на вопрос. Напиши только переписанный вопрос одной строкой."""


def rewrite_question(llm, question):
    """Вопрос, переписанный qwen3 грамотно по-русски; пусто — если ответ не похож на вопрос."""
    rq = llm([{"role": "system", "content": REWRITE_SYSTEM},
              {"role": "user", "content": question}]).strip().strip("«»\"'").splitlines()
    rq = rq[0].strip() if rq else ""
    return rq if 0 < len(rq) <= 3 * len(question) + 40 else ""


def direct_kk(llm, messages, chunks_text, k=5):
    """Запасной путь (без переводчика): строгое правило языка → автоперевод своей qwen3 при > 10%
    русских слов → точечная замена терминов по словарю."""
    from src.assistant import cited_numbers
    ans = llm(with_kk_rule(messages)).strip()
    info = {"mode": "direct", "ru_share_first": round(ru_share(ans), 2), "translated": False}
    if ru_share(ans) > RU_SHARE_MAX:
        tr = llm(translate_messages(ans)).strip()
        if tr and ru_share(tr) < ru_share(ans) and cited_numbers(tr, k) == cited_numbers(ans, k):
            ans, info["translated"] = tr, True
    ans, info["postedit_ok"] = postedit(llm, ans, k)
    return ans, info


def kk_answer(llm, translator, question, chunks, k=5, retry=True):
    """Казахский ответ.
    С переводчиком (issai/tilmash): qwen3 отвечает по-русски (так она точнее, этап 6) → переводчик
    переводит по предложениям → check_translation. Если числа, ссылки [n] или «не более/не менее»
    разошлись — перевод не показываем, идём запасным путём direct_kk. Если остались русские термины —
    точечная замена. Без переводчика — сразу direct_kk.
    retry: если модель отказала, а фрагменты есть — qwen3 переписывает вопрос грамотно по-русски
    (rewrite_question) и отвечает ещё раз на тех же фрагментах (09.12, замер — src/kk_noisy_exp.py)."""
    from src.generation import REFUSAL, build_messages
    from src.assistant import is_refusal
    text = "\n".join(c["text"] for c in chunks)
    if translator is None:
        ans, info = direct_kk(llm, build_messages(question, "kk", chunks), text, k)
        if retry and chunks and is_refusal(ans):
            rq = rewrite_question(llm, question)
            if rq:
                ans2, d = direct_kk(llm, build_messages(rq, "kk", chunks), text, k)
                info = {**d, "retry": {"question": rq, "refusal": is_refusal(ans2)}}
                ans = ans2
        return ans, info
    draft = llm(build_messages(question, "ru", chunks)).strip()
    info = {"mode": "pivot", "draft_ru": draft, "translated": True}
    if retry and chunks and is_refusal(draft):
        rq = rewrite_question(llm, question)
        if rq:
            draft2 = llm(build_messages(rq, "ru", chunks)).strip()
            info["retry"] = {"question": rq, "draft_ru": draft2, "refusal": is_refusal(draft2)}
            if not is_refusal(draft2):
                draft = info["draft_ru"] = draft2
    if is_refusal(draft):
        return REFUSAL["kk"], {**info, "translated": False}
    tail = ""
    if REFUSAL["ru"] in draft:                  # «ответ + отказ» (слабость qwen3) — фразу отказа сохраняем
        draft, tail = draft.replace(REFUSAL["ru"], "").strip(), " " + REFUSAL["kk"]
    # черновик уже казахский (вопрос был казахский) — не переводим. Русские черновики dev: ru_share 0.20–0.60,
    # казахские — 0.00; у казахских слов часто нет особых букв («Емтихан сессиясы басталады»), поэтому
    # решаем по доле русских слов, а не по казахским буквам
    if ru_share(draft) <= RU_SHARE_MAX:
        kk, info["translated"] = draft, False
    else:
        kk = translator(draft)
    problems = check_translation(draft, kk, k) if info["translated"] else {}
    info["check"] = problems
    if any(p in problems for p in HARD):
        ans, d = direct_kk(llm, build_messages(question, "kk", chunks), text, k)
        return ans, {**info, **d, "mode": "pivot→direct", "rejected_translation": kk}
    kk, info["postedit_ok"] = postedit(llm, kk, k)
    return kk + tail, info
