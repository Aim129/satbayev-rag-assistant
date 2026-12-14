# Мультиязычный RAG-ассистент для студентов (kk / ru / en) — исследовательская версия

Задание: `../diplom/PROMPT.md`. Чистый Python, sentence-transformers, FAISS/NumPy, без LangChain/LlamaIndex.

```
docs/        документы .txt (UTF-8)
data/        questions.csv
src/         код
results/     метрики, конфигурации, разбор ошибок; summary.md — для диплома
tests/fixtures/  ТЕСТОВЫЕ ЗАГЛУШКИ для проверки скриптов, в результаты не входят
```

## Установка
```powershell
python -m venv --system-site-packages .venv   # torch с CUDA берётся из системного Python
.venv\Scripts\python -m pip install -r requirements.txt
```

## Команды
| Что | Команда |
|---|---|
| Проверка окружения и GPU | `.venv\Scripts\python -m src.check_env` |
| Проверка данных | `.venv\Scripts\python -m src.check_data` |
| Этап 1: baseline (dev) | `.venv\Scripts\python -m src.run_baseline` |
| Чат в браузере (этап 8, Ollama запущена) | `.venv\Scripts\python -m src.chat_app` → http://127.0.0.1:8000 |
| Админ-панель (документы чата в kb/) | http://127.0.0.1:8000/admin при запущенном `src.chat_app` |
| Один вопрос из консоли | `.venv\Scripts\python -m src.assistant ask "вопрос"` |
| Сверка поиска на CPU с этапом 6 (dev) | `.venv\Scripts\python -m src.assistant check` |
| Язык kk-ответов чата: варианты на dev | `.venv\Scripts\python -m src.kk_lang_exp run --variant pivot_mt_protect`, затем `... summary` |
| Тест конвейера на заглушках | `.venv\Scripts\python -m tests.test_assistant` |
| Проверка скрипта на заглушках | `.venv\Scripts\python -m src.check_data --questions tests/fixtures/questions.csv --docs tests/fixtures/docs` |

## Данные (перенесены из ../diplom: `python -m src.import_from_diplom`)
- `docs/` — 51 официальный документ Satbayev University (текст извлечён в старом проекте PyMuPDF/OCR). Страницы разделены символом `\f`. Не перенесён «Этический кодекс обучающихся 2024» (кириллица извлечена латиницей).
- `data/questions.csv` — 156 вопросов, 79 групп (ru 62, kk 46, en 48; answerable 134, no_answer 22 = 14%; dev 104 / test 52; cross_lingual 73). Вопросы и эталоны — из старого набора `test_set.jsonl`; split заново 70/30 по group_id (seed 42).
- `evidence`: автоматически выбранное окно текста страницы (≤150 символов, проверено глазами) или ручная цитата из `data/evidence_manual.json`. Исключены: multi_doc (9 вопросов — формат допускает один документ) и 5 вопросов, где таблица после OCR не даёт связной цитаты (группы q016, q042, q043).
- Календари и РУП — трёхъязычные (kk/ru/en), вопросы по ним не считаются межъязыковыми.

## Этапы
- [x] 0. Подготовка
- [x] 1. Baseline (500/100, multilingual-e5-base, топ-5): dev R@5 0.27, MRR 0.167
- [x] 2. Разбиение (`python -m src.run_chunking`): 300/500/800/по пунктам — оставлен 500/100
- [x] 3. Эмбеддинги (`python -m src.run_embeddings`): e5-base / BGE-M3 / kazakh-e5 / granite-kk — выбран BGE-M3
- [x] 4. Поиск (`python -m src.run_search`): BM25 слова / BM25 4-граммы / dense / гибрид RRF — выбран dense BGE-M3
- [x] 5. Реранкер (`python -m src.run_rerank`): без / bge-reranker-v2-m3 20→5 — оставлен без реранкера
- [~] 6. LLM: `python -m src.generation contexts` (фрагменты один раз) → `python -m src.generation run --llm ollama:<модель>` / `--llm api` (ключ в `.env`, см. `.env.example`) → ручная оценка в CSV → `python -m src.summarize_llm` · 7. Финал · 8. Продукт
