# Steam Discount Agent

AI-агент для подбора игр в Steam, проверки актуальных скидок и исторических минимумов цен, а также управления вишлистом уведомлений. Проект объединяет оба направления зачетного задания (мультиинструментальный агент и векторный поиск RAG) в единое приложение со слоистой архитектурой, REST API на FastAPI и веб-интерфейсом на Streamlit.

## Содержание

- [Возможности и соответствие требованиям](#возможности-и-соответствие-требованиям)
- [Архитектура проекта](#архитектура-проекта)
- [Структура репозитория](#структура-репозитория)
- [Инструменты агента (4 tools)](#инструменты-агента-4-tools)
- [Векторный поиск Qdrant и оценка качества](#векторный-поиск-qdrant-и-оценка-качества)
- [Демонстрация многоходового диалога и памяти PostgreSQL](#демонстрация-многоходового-диалога-и-памяти-postgresql)
- [Трейсинг и датасет в Langfuse Cloud](#трейсинг-и-датасет-в-langfuse-cloud)
- [Быстрый старт](#быстрый-старт)
- [Скриншоты работы системы](#скриншоты-работы-системы)

---

## Возможности и соответствие требованиям

| Требование задания | Реализация в проекте |
| :--- | :--- |
| Агент с переключением инструментов (минимум 3) | LangGraph-агент на базе `GigaChat-2` с **4 инструментами** (`search_games_kb`, `search_steam_game`, `check_price_history`, `manage_wishlist`) |
| Логирование выбора инструмента агентом | Middleware `@wrap_tool_call` (`log_tool_selection_middleware`) логирует имя инструмента, аргументы, время выполнения и превью ответа; результаты также видны в Streamlit UI |
| Векторная БД и семантический поиск (RAG) | Docker-контейнер **Qdrant v1.13.4** (`steam_games_kb`, 24 карточки игр, эмбеддинги `intfloat/multilingual-e5-small`, cosine similarity) |
| Логирование чанков и использование данных БД в ответе | `RagService.search_games` логирует `doc_id`, `title`, `score` и превью каждого чанка; извлеченные чанки передаются в ответ API и раскрываются в UI |
| Метрики качества извлечения | Расчет `Hit@1`, `Hit@3`, `Recall@3`, `MRR@5`, `NDCG@5` на размеченном наборе из 16 русскоязычных запросов (`scripts/run_eval.py`) |
| Память диалога | **PostgreSQL 16** + `langgraph-checkpoint-postgres` (`PostgresSaver`), история сохраняется между ходами по `thread_id` |
| Трейсинг и датасет в Langfuse | Интеграция с **Langfuse Cloud**: автоматический трейсинг запусков через `CallbackHandler`, загруженный датасет `steam_games_rag_eval_v1` (16 items) и эксперимент `qdrant_e5_small_top5` |
| Интерфейс и инженерная культура | Слоистая архитектура, **FastAPI** + **Streamlit UI**, `pytest` (11 тестов), `ruff`, GitHub Actions CI |

---

## Архитектура проекта

Приложение построено по слоистой архитектуре с четким разделением ответственности:

```mermaid
flowchart TD
    UI["Presentation: Streamlit UI (src/ui/app.py)"]
    API["Presentation: FastAPI REST API (src/api/)"]
    AGENT["Services: SteamAgentService + LangGraph (src/services/agent_service.py)"]
    TOOLS["Tool Adapters: 4 @tool (src/tools/game_tools.py)"]
    RAG["Services: RagService (e5-small)"]
    WL["Services: WishlistService"]
    EXT["External Clients: Steam Store API + CheapShark API"]
    DOMAIN["Domain Models (src/domain/models.py)"]
    QDRANT["Repository / DB: Qdrant v1.13.4 (Vector Search)"]
    PG["Repository / DB: PostgreSQL 16 (Wishlist + PostgresSaver Checkpoints)"]
    LF["Observability: Langfuse Cloud (Traces + RAG Eval Dataset)"]

    UI --> API
    API --> AGENT
    API --> RAG
    API --> WL
    AGENT --> TOOLS
    AGENT --> PG
    AGENT --> LF
    TOOLS --> RAG
    TOOLS --> WL
    TOOLS --> EXT
    RAG --> QDRANT
    RAG --> DOMAIN
    WL --> PG
    WL --> EXT
    WL --> DOMAIN
```

Слои:
- **Presentation (`src/api/`, `src/ui/`)**: тонкие HTTP-роутеры FastAPI, Pydantic-схемы валидации, DI-контейнер и клиентский веб-интерфейс Streamlit. Бизнес-логика в роутерах отсутствует.
- **Services (`src/services/`)**: оркестрация агента (`SteamAgentService`), векторный поиск и расчет метрик (`RagService`), логика вишлиста и алертов (`WishlistService`), HTTP-клиенты к публичным API Steam и CheapShark.
- **Tool Adapters (`src/tools/`)**: 4 тонких `@tool`-адаптера LangChain поверх сервисного слоя + per-turn буфер `ContextVar` для безопасного возврата чанков в API/UI.
- **Domain (`src/domain/`)**: чистые датаклассы предметной области (`GameChunk`, `SteamGamePrice`, `DealHistory`, `WishlistItem`, `DiscountAlertEvent`, `AgentTurnResult`).
- **Repositories & Infrastructure (`src/repositories/`, `src/infrastructure/`)**: работа с Qdrant и PostgreSQL, `PostgresCheckpointerManager`, клиент Langfuse и конфигурация логирования `loguru`.

---

## Структура репозитория

```text
steam-discount-agent/
├── .github/workflows/ci.yml      # GitHub Actions: ruff + pytest
├── data/
│   ├── games_kb.json             # 24 структурированные карточки игр Steam для Qdrant
│   └── rag_eval_dataset.json     # 16 размеченных запросов для оценки RAG (relevant_doc_ids, ground_truth)
├── docs/
│   ├── rag_metrics.png           # График метрик качества векторного поиска Qdrant
│   ├── eval_report.json          # Детальный отчет оценки RAG по каждому запросу
│   └── demo_run.json             # Сохраненный лог 5-ходового живого прогона агента
├── scripts/
│   ├── index_qdrant.py           # Индексация базы знаний игр в Qdrant
│   ├── run_eval.py               # Оценка качества Qdrant + выгрузка датасета и эксперимента в Langfuse
│   └── run_demo.py               # Многоходовая демонстрация всех 4 инструментов, памяти и трейсинга
├── src/
│   ├── config.py                 # Настройки приложения (Pydantic BaseSettings)
│   ├── domain/models.py          # Доменные сущности
│   ├── infrastructure/           # Logging, PostgresCheckpointerManager, Langfuse client
│   ├── repositories/             # QdrantGameRepository, PostgresWishlistRepository
│   ├── services/                 # Agent, RAG, Wishlist, Steam Store & CheapShark clients
│   ├── tools/game_tools.py       # 4 инструмента агента
│   ├── api/                      # FastAPI приложение, роутеры, схемы и DI
│   └── ui/app.py                 # Веб-интерфейс Streamlit
├── tests/                        # Юнит-тесты метрик RAG, логики скидок и REST API
├── docker-compose.yml            # PostgreSQL 16 (:5434) + Qdrant v1.13.4 (:6333)
├── Makefile                      # Команды запуска и проверки
├── pyproject.toml                # Зависимости (uv) и конфигурация ruff/pytest
└── .env.example                  # Шаблон переменных окружения
```

---

## Инструменты агента (4 tools)

1. **`search_games_kb(query, top_k)`** - семантический векторный поиск по коллекции `steam_games_kb` в Qdrant. Вызывается для подбора игр по жанру, атмосфере, механикам, отзывам и системным требованиям.
2. **`search_steam_game(title)`** - обращение к публичному Steam Store API (`storesearch` + `appdetails`) с приоритетом точного совпадения названия. Возвращает актуальную цену в USD, процент скидки, `appid` и ссылку в магазине.
3. **`check_price_history(title)`** - обращение к CheapShark API для проверки исторического минимума цены (all-time low) и формирования рекомендации, выгодно ли покупать сейчас.
4. **`manage_wishlist(action, game_title, target_price_usd)`** - CRUD-управление таблицей `wishlist_alerts` в PostgreSQL (`add`, `list`, `remove`) и проверка текущих скидок (`check_alerts`) с записью сработавших уведомлений в `discount_notifications`.

---

## Векторный поиск Qdrant и оценка качества

База знаний `data/games_kb.json` (24 игры Steam) проиндексирована в Qdrant (`dim=384`, метрика `COSINE`, модель `intfloat/multilingual-e5-small` с префиксами `passage:` и `query:`).

Результаты оценки на 16 размеченных запросах (`uv run python scripts/run_eval.py`, полный отчет в [docs/eval_report.json](docs/eval_report.json)):

| Метрика | Значение | Интерпретация |
| :--- | :---: | :--- |
| **Hit@1** | **0.8750** | В 14 из 16 запросов целевая игра оказалась на 1-м месте |
| **Hit@3** | **0.9375** | В 15 из 16 запросов целевая игра вошла в топ-3 выдачи |
| **Recall@3** | **0.9375** | Полнота извлечения по топ-3 чанкам |
| **MRR@5** | **0.9219** | Средний обратный ранг первого релевантного документа |
| **NDCG@5** | **0.9414** | Нормализованный дисконтированный выигрыш с учетом позиции |

![Качество векторного поиска Qdrant](docs/rag_metrics.png)

Анализ 2 неидеальных кейсов (подтверждает честность оценки без переобучения на датасет):
- В запросе про мрачную RPG с алхимией и охотой на чудовищ `The Witcher 3: Wild Hunt` (score `0.8558`) уступил `Hades` (`0.8582`) всего на `0.0024` и занял 2-е место (`Hit@3 = 1.0`).
- В запросе про сложную souls-like игру с открытым миром модель спутала две игры студии FromSoftware: `Sekiro: Shadows Die Twice` оказался выше `ELDEN RING` (ранг 4, `Hit@5 = 1.0`). Добавление гибридного поиска (BM25 + dense) или Cross-Encoder реранкера является естественным шагом для дальнейшего роста `Hit@1`.

Пример структурированного логирования извлеченных чанков из Qdrant:

```text
[Agent Tool Selected] >>> search_games_kb({'query': 'динамичный изометрический рогалик по древнегреческой мифологии с отличными отзывами', 'top_k': 3})
[RAG / Qdrant] Запрос: 'динамичный изометрический рогалик по древнегреческой мифологии с отличными отзывами' -> извлечено 3 чанков:
  [chunk #1] doc_id=hades | title='Hades' | score=0.8691 | preview='Hades - динамичный изометрический экшен-рогалик от Supergiant Games по мотивам древнегреческой ...'
  [chunk #2] doc_id=slay_the_spire | title='Slay the Spire' | score=0.8282 | preview='Slay the Spire - эталонный карточный пошаговый рогалик (deckbuilder). Игрок выбирает одного из ...'
  [chunk #3] doc_id=disco_elysium | title='Disco Elysium - The Final Cut' | score=0.8175 | preview='Disco Elysium - детективная ролевая игра полностью без традиционной боевой системы, построенная...'
```

---

## Демонстрация многоходового диалога и памяти PostgreSQL

Скрипт `scripts/run_demo.py` выполняет 5 последовательных ходов в рамках одной сессии (`thread_id='demo-31ca42a7'`, полный лог в [docs/demo_run.json](docs/demo_run.json)). На ходах 2-4 пользователь не называет игру явно ("первая рекомендованная игра", "ее", "эту игру"), а агент корректно восстанавливает контекст из PostgreSQL (`langgraph-checkpoint-postgres`, сохранено **27 записей** в таблице `checkpoints`):

| Ход | Запрос пользователя | Выбранный инструмент | Ключевой результат |
| :---: | :--- | :--- | :--- |
| 1 | Посоветуй динамичный изометрический рогалик по древнегреческой мифологии... | `search_games_kb` | Извлечены 3 чанка из Qdrant (`Hades`, `score=0.8691`), агент сформировал рекомендацию строго по данным базы знаний |
| 2 | Сколько сейчас стоит первая рекомендованная игра в Steam? | `search_steam_game` | Из памяти восстановлен `Hades`; Steam Store API вернул `$6.24` (`-75%` от `$24.99`) |
| 3 | Проверь ее исторический минимум цены и скажи, стоит ли покупать прямо сейчас. | `check_price_history` | CheapShark API подтвердил исторический минимум `$6.24` и выдал рекомендацию к покупке |
| 4 | Добавь эту игру в мой вишлист с целевой ценой 30 долларов, а затем проверь скидки... | `manage_wishlist` (`add`), `manage_wishlist` (`check_alerts`) | Игра добавлена в PostgreSQL (`wishlist_alerts`), сработал алерт (`$6.24 <= $30.00`, `-75%`), уведомление записано в `discount_notifications` |
| 5 | Покажи весь мой текущий вишлист. | `manage_wishlist` (`list`) | Возвращен актуальный список отслеживаемых игр из PostgreSQL |

---

## Трейсинг и датасет в Langfuse Cloud

- Все вызовы агента автоматически трейсятся в Langfuse Cloud через `langfuse.langchain.CallbackHandler` с метаданными `langfuse_session_id` (`thread_id`), `langfuse_user_id` и тегами `["steam-discount-agent", "langgraph"]`.
- В раздел **Datasets** загружен оценочный датасет **`steam_games_rag_eval_v1`** (16 тестовых пар запрос / эталонные `relevant_doc_ids` и `ground_truth`) и выполнен прогон **`qdrant_e5_small_top5`** с фиксацией метрик `hit_at_1`, `hit_at_3`, `recall_at_3`, `mrr_at_5`, `ndcg_at_5` по каждому элементу.

---

## Быстрый старт

### 1. Подготовка окружения

```bash
cp .env.example .env
# Заполните GIGACHAT_CREDENTIALS, LANGFUSE_PUBLIC_KEY и LANGFUSE_SECRET_KEY в .env
```

### 2. Запуск инфраструктуры и установка зависимостей

```bash
docker compose up -d
uv sync --group dev
```

Поднимаются два контейнера:
- PostgreSQL 16: `127.0.0.1:5434` (`steam_agent_db`)
- Qdrant v1.13.4: `http://127.0.0.1:6333` (веб-дашборд: `http://127.0.0.1:6333/dashboard`)

### 3. Индексация Qdrant, оценка RAG и демо-прогон

```bash
uv run python scripts/index_qdrant.py
uv run python scripts/run_eval.py
uv run python scripts/run_demo.py
```

### 4. Запуск FastAPI и Streamlit UI

В первом терминале (бэкенд API, Swagger доступен по `http://127.0.0.1:8000/docs`):

```bash
uv run uvicorn src.api.app:app --host 127.0.0.1 --port 8000 --reload
```

Во втором терминале (веб-интерфейс на `http://localhost:8501`):

```bash
uv run streamlit run src/ui/app.py --server.port 8501
```

### 5. Проверка качества кода и тесты

```bash
uv run ruff check src tests scripts
uv run pytest -v
```

---

## Скриншоты работы системы

Раздел предназначен для визуальных подтверждений работы Langfuse Cloud (Traces и Datasets), Qdrant Dashboard и интерфейса Streamlit (добавляются в папку `docs/screenshots/`).
