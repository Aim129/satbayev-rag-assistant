"""Этап 6. Генерация ответов: одинаковые фрагменты и одинаковый промпт для всех LLM.

Шаг 1 (один раз): фиксируем фрагменты — итоговый поиск этапов 1–5 (500/100, BGE-M3, топ-5):
    .venv\\Scripts\\python -m src.generation contexts
Шаг 2: ответы модели (локальная через Ollama или через API):
    .venv\\Scripts\\python -m src.generation run --llm ollama:qwen3:4b-instruct-2507-q4_K_M
    .venv\\Scripts\\python -m src.generation run --llm api
    (--limit N — быстрая проверка на N вопросах; результат не для отчёта)
    --variant <имя> — улучшение qwen3 по шагам (одно изменение за шаг, см. VARIANTS);
    файл: stage6_answers_<модель>__<вариант>_dev.csv

API: настройки только в .env (в .gitignore), пример — .env.example:
    LLM_API_PROVIDER=anthropic | openai   (openai = любой OpenAI-совместимый сервис)
    LLM_API_KEY=...
    LLM_API_MODEL=...
    LLM_API_BASE_URL=...                  (необязательно)

Выгрузка: results/stage6_answers_<модель>_dev.csv — ответы + пустые колонки для ручной оценки 0/1:
faithful (верность источнику), correct (правильность), lang_ok (язык ответа), refusal_ok
(корректность отказа). Колонки auto_* — подсказки скрипта, не результат.
"""
import argparse
import csv
import json
import os
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CONTEXTS = RESULTS / "stage6_contexts_dev.json"

GEN = {"temperature": 0.0, "max_tokens": 512, "num_ctx": 4096}
LANG_NAME = {"ru": "русском", "kk": "казахском", "en": "английском"}
REFUSAL = {
    "ru": "Информация не найдена в доступных источниках.",
    "kk": "Қолжетімді дереккөздерде ақпарат табылмады.",
    "en": "Information not found in the available sources.",
}

SYSTEM = """Ты — ассистент для студентов Satbayev University. Ты отвечаешь на вопросы только по фрагментам официальных документов университета, которые даны ниже.
Правила:
1. Используй только информацию из фрагментов. Ничего не добавляй из своих знаний.
2. После каждого факта ставь ссылку на номер фрагмента в квадратных скобках, например [2].
3. Если во фрагментах нет ответа на вопрос, ответь ровно одной фразой: «{refusal}» — и ничего больше.
4. Отвечай на {lang_name} языке, даже если фрагменты на другом языке.
5. Отвечай кратко: 1–5 предложений."""


# Версия 2 промпта (шаг улучшения qwen3): правило языка — на языке ответа и ещё раз после вопроса;
# фразу отказа нельзя добавлять к ответу; предупреждение о разных уровнях обучения и годах.
SYSTEM_V2 = """Ты — ассистент для студентов Satbayev University. Ты отвечаешь на вопросы только по фрагментам официальных документов университета, которые даны ниже.
Правила:
1. Используй только информацию из фрагментов. Ничего не добавляй из своих знаний.
2. После каждого факта ставь ссылку на номер фрагмента в квадратных скобках, например [2]. Номера — только от 1 до 5.
3. Фрагменты могут относиться к разным уровням обучения (бакалавриат, магистратура, докторантура) и разным учебным годам. Если это важно для ответа, укажи, к какому уровню и году относится информация.
4. Если во фрагментах нет ответа на вопрос, ответь ровно одной фразой: «{refusal}» — и ничего больше. Если ответ есть, эту фразу не добавляй.
5. {lang_rule}
6. Отвечай кратко: 1–5 предложений."""
LANG_RULE = {
    "ru": "Пиши ответ только на русском языке.",
    "kk": "Жауапты тек қазақ тілінде жаз, фрагменттер орыс тілінде болса да. (Отвечай только на казахском языке.)",
    "en": "Write the answer only in English, even if the fragments are in Russian.",
}
LANG_TAIL = {"ru": "Язык ответа: русский.", "kk": "Жауап тілі: қазақ тілі.", "en": "Answer language: English."}

# Этап 7, ablation: из итогового варианта (rp11, промпт SYSTEM) убирается одна часть.
# Без правила отказа: SYSTEM без пункта 3, остальные пункты те же.
SYSTEM_NOREFUSAL = """Ты — ассистент для студентов Satbayev University. Ты отвечаешь на вопросы только по фрагментам официальных документов университета, которые даны ниже.
Правила:
1. Используй только информацию из фрагментов. Ничего не добавляй из своих знаний.
2. После каждого факта ставь ссылку на номер фрагмента в квадратных скобках, например [2].
3. Отвечай на {lang_name} языке, даже если фрагменты на другом языке.
4. Отвечай кратко: 1–5 предложений."""

# Без RAG: модель не получает фрагментов, поэтому убраны и правила про фрагменты (1, 2);
# правило отказа, языка и краткости сохранены.
SYSTEM_NORAG = """Ты — ассистент для студентов Satbayev University. Ответь на вопрос студента.
Правила:
1. Если ты не знаешь ответа, ответь ровно одной фразой: «{refusal}» — и ничего больше.
2. Отвечай на {lang_name} языке.
3. Отвечай кратко: 1–5 предложений."""

# Варианты улучшения: на каждом шаге меняется одна часть (сравнение — с предыдущим принятым шагом).
VARIANTS = {
    "rp11": {"options": {"repeat_penalty": 1.1}, "prompt": 1},           # шаг 1: штраф за повторы
    "rp11_prompt2": {"options": {"repeat_penalty": 1.1}, "prompt": 2},   # шаг 2: + промпт v2
    # этап 7, ablation (база — rp11)
    "rp11_norefusal": {"options": {"repeat_penalty": 1.1}, "prompt": "norefusal"},
    "rp11_norag": {"options": {"repeat_penalty": 1.1}, "prompt": "norag"},
}
PROMPTS = {1: SYSTEM, 2: SYSTEM_V2, "norefusal": SYSTEM_NOREFUSAL, "norag": SYSTEM_NORAG}


def build_messages(question, lang, chunks, prompt=1):
    ctx = "\n\n".join(f"[{i}] Документ: {c['doc']}, стр. {c['page']}\n{c['text']}"
                      for i, c in enumerate(chunks, 1))
    if prompt == 2:
        system = SYSTEM_V2.format(refusal=REFUSAL[lang], lang_rule=LANG_RULE[lang])
        user = f"Фрагменты:\n\n{ctx}\n\nВопрос: {question}\n{LANG_TAIL[lang]}"
    elif prompt == "norefusal":
        system = SYSTEM_NOREFUSAL.format(lang_name=LANG_NAME[lang])
        user = f"Фрагменты:\n\n{ctx}\n\nВопрос: {question}"
    elif prompt == "norag":
        system = SYSTEM_NORAG.format(refusal=REFUSAL[lang], lang_name=LANG_NAME[lang])
        user = f"Вопрос: {question}"
    else:
        system = SYSTEM.format(refusal=REFUSAL[lang], lang_name=LANG_NAME[lang])
        user = f"Фрагменты:\n\n{ctx}\n\nВопрос: {question}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


# ---------- клиенты ----------
def ollama_client(model, extra=None):
    import ollama
    opts = {"temperature": GEN["temperature"], "num_predict": GEN["max_tokens"], "num_ctx": GEN["num_ctx"],
            **(extra or {})}
    if "4b" in model:
        opts["num_gpu"] = 99  # 4B целиком в GPU (иначе часть слоёв на CPU и ответ в разы дольше)

    def call(messages):
        r = ollama.chat(model=model, messages=messages, options=opts, keep_alive="30m")
        return r["message"]["content"]
    return call, {"backend": "ollama", "model": model, "options": opts}


def api_client():
    import requests
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    provider = os.environ.get("LLM_API_PROVIDER", "").lower()
    key, model = os.environ.get("LLM_API_KEY"), os.environ.get("LLM_API_MODEL")
    if not (provider and key and model):
        raise SystemExit("Нет настроек API: заполните LLM_API_PROVIDER, LLM_API_KEY, LLM_API_MODEL в .env")

    if provider == "anthropic":
        url = os.environ.get("LLM_API_BASE_URL", "https://api.anthropic.com") + "/v1/messages"

        def call(messages):
            system = messages[0]["content"]
            r = requests.post(url, timeout=120, headers={
                "x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
                json={"model": model, "system": system, "messages": messages[1:],
                      "max_tokens": GEN["max_tokens"], "temperature": GEN["temperature"]})
            r.raise_for_status()
            return "".join(b.get("text", "") for b in r.json()["content"])
    elif provider == "openai":
        url = os.environ.get("LLM_API_BASE_URL", "https://api.openai.com/v1") + "/chat/completions"

        def call(messages):
            r = requests.post(url, timeout=120, headers={"Authorization": f"Bearer {key}"},
                              json={"model": model, "messages": messages,
                                    "max_tokens": GEN["max_tokens"], "temperature": GEN["temperature"]})
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
    else:
        raise SystemExit(f"Неизвестный LLM_API_PROVIDER={provider!r} (anthropic | openai)")
    return call, {"backend": "api", "provider": provider, "model": model}


# ---------- подсказки для ручной оценки ----------
KK = set("әғқңөұүһіӘҒҚҢӨҰҮҺІ")


def detect_lang(text):
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return ""
    if sum(c in KK for c in letters) > 0.01 * len(letters):
        return "kk"
    lat = sum("a" <= c.lower() <= "z" for c in letters)
    return "en" if lat > 0.5 * len(letters) else "ru"


def is_refusal(text):
    t = text.lower()
    return any(p.lower().rstrip(".") in t for p in REFUSAL.values()) or "не найдена" in t or "not found" in t


# ---------- шаги ----------
def make_contexts(split="dev", model="BAAI/bge-m3", path=CONTEXTS, size=500, overlap=100):
    """Фрагменты для генерации. По умолчанию — итоговый поиск на dev (этап 6).
    Этап 7: split="test" (финальный прогон) или другая модель (ablation)."""
    from src.chunking import chunk_fixed, load_docs
    from src.evaluate import is_relevant, load_questions, quote_spans
    from src.retrievers import DenseRetriever

    docs = load_docs()
    chunks = chunk_fixed(docs, size, overlap)
    bge = model == "BAAI/bge-m3"
    r = DenseRetriever(model, chunks, fp16=bge, batch_size=8 if bge else 32)
    out = []
    for q in load_questions(split).itertuples():
        top = r.search(q.question, 5)
        hit = 0
        if q.type == "answerable":
            spans = quote_spans(docs, q.document, q.evidence)
            hit = next((i + 1 for i, ci in enumerate(top) if is_relevant(chunks[ci], q.document, spans)), 0)
        out.append({**q._asdict(), "retrieval_rank": hit,
                    "chunks": [{k: chunks[ci][k] for k in ("doc", "page", "text")} for ci in top]})
    out = [{k: v for k, v in x.items() if k != "Index"} for x in out]
    desc = f"fixed {size}/{overlap}, {model}{' fp16' if bge else ''}, dense top-5"
    path.write_text(json.dumps({"retrieval": desc, "split": split, "questions": out},
                               ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Сохранено {len(out)} вопросов ({split}) → {path}")


MANUAL = ["faithful", "correct", "lang_ok", "refusal_ok", "notes"]


def run(llm, limit=None, variant=None, contexts=CONTEXTS, path=None):
    """path — куда сохранить CSV (этап 7); по умолчанию stage6_answers_<модель>[__<вариант>]_dev.csv."""
    data = json.loads(contexts.read_text(encoding="utf-8"))
    qs = data["questions"][:limit] if limit else data["questions"]
    if llm == "api":
        call, cfg = api_client()
    elif llm.startswith("ollama:"):
        call, cfg = ollama_client(llm.split(":", 1)[1], VARIANTS[variant]["options"] if variant else None)
    else:
        raise SystemExit("--llm ollama:<модель> или api")
    prompt = VARIANTS[variant]["prompt"] if variant else 1
    tag = re.sub(r"[^\w.-]+", "_", cfg["model"]) + (f"__{variant}" if variant else "")
    suffix = f"_limit{limit}" if limit else ""
    path = path or RESULTS / f"stage6_answers_{tag}_dev{suffix}.csv"

    call(build_messages("Тест", "ru", qs[0]["chunks"], prompt))  # прогрев (загрузка модели)
    rows, total = [], 0.0
    for i, q in enumerate(qs, 1):
        t = time.perf_counter()
        try:
            ans = call(build_messages(q["question"], q["lang"], q["chunks"], prompt)).strip()
        except Exception as e:  # noqa: BLE001 — ошибку записываем, прогон не прерываем
            ans = f"<ОШИБКА: {e}>"
        dt = time.perf_counter() - t
        total += dt
        cited = sorted({int(n) for n in re.findall(r"\[(\d)\]", ans) if 1 <= int(n) <= 5})
        rows.append({
            "id": q["id"], "group_id": q["group_id"], "lang": q["lang"], "type": q["type"],
            "cross_lingual": q["cross_lingual"], "question": q["question"],
            "gold_answer": q["answer"], "gold_document": q["document"], "gold_evidence": q["evidence"],
            "retrieval_rank": q["retrieval_rank"],
            "context": " || ".join(f"[{j}] {c['doc']} стр.{c['page']}" for j, c in enumerate(q["chunks"], 1)),
            "answer": ans, "seconds": round(dt, 1),
            "auto_refusal": int(is_refusal(ans)), "auto_lang": detect_lang(ans),
            "auto_cited": " ".join(map(str, cited)),
            **{m: "" for m in MANUAL},
        })
        print(f"{i}/{len(qs)} {q['id']} {dt:.1f} с")
    with path.open("w", encoding="utf-8-sig", newline="") as fh:  # utf-8-sig — чтобы Excel открыл кириллицу
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    meta = {**cfg, "generation": GEN, "retrieval": data["retrieval"], "n": len(rows),
            "sec_per_answer": round(total / len(rows), 1),
            "hardware": "i5-12500H / 16GB / RTX 3050 Laptop 4GB", "variant": variant,
            "split": data.get("split", "dev"), "contexts": contexts.name,
            "system_prompt": PROMPTS[prompt],
            "date": time.strftime("%Y-%m-%d %H:%M")}
    path.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n{path.name}: {len(rows)} ответов, {meta['sec_per_answer']} с/ответ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["contexts", "run"])
    ap.add_argument("--llm")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--variant", choices=list(VARIANTS))
    a = ap.parse_args()
    make_contexts() if a.step == "contexts" else run(a.llm, a.limit, a.variant)


if __name__ == "__main__":
    main()
