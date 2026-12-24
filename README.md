# Steam Discount Agent

AI-агент для подбора игр в Steam, проверки актуальных цен и исторических минимумов, а также отслеживания скидок по вишлисту. Реализован на базе LangGraph (`GigaChat-2`), векторного поиска Qdrant с Cross-Encoder реранкингом, памяти диалога в PostgreSQL (`langgraph-checkpoint-postgres`), трейсинга Langfuse Cloud, REST API на FastAPI и веб-интерфейса на Streamlit.

## Содержание

- [Возможности](#возможности)
- [Структура репозитория](#структура-репозитория)
- [Use Case и архитектура системы](#use-case-и-архитектура-системы)
- [Инструменты агента и защита ввода](#инструменты-агента-и-защита-ввода)
- [Оценка векторного поиска и RAGAS](#оценка-векторного-поиска-и-ragas)
- [Многоходовой диалог и память PostgreSQL](#многоходовой-диалог-и-память-postgresql)
- [Трейсинг и датасет в Langfuse Cloud](#трейсинг-и-датасет-в-langfuse-cloud)
- [Быстрый старт](#быстрый-старт)
- [Скриншоты работы системы](#скриншоты-работы-системы)

---

## Возможности

| Компонент | Реализация |
| :--- | :--- |
| Агент и маршрутизация инструментов | LangGraph-агент на `GigaChat-2` с 4 инструментами (`search_games_kb`, `search_steam_game`, `check_price_history`, `manage_wishlist`) |
| Логирование выбора инструментов | Middleware `@wrap_tool_call` (`log_tool_selection_middleware`) логирует имя инструмента, аргументы, время выполнения и превью ответа |
| Векторная БД и реранкинг | Qdrant v1.13.4 (`steam_games_kb`, 24 карточки игр, `intfloat/multilingual-e5-small`) + Cross-Encoder (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`) с фильтрацией по порогу релевантности |
| Логирование чанков | `RagService.search_games` логирует `doc_id`, `title`, `score` и текст чанков; источники ответа раскрываются в UI |
| Метрики качества RAG | Сравнение Qdrant Dense и Qdrant + Cross-Encoder (`Hit@1`, `Hit@3`, `Recall@3`, `MRR@5`, `NDCG@5`, N=16) и оценка RAGAS (`Faithfulness`, `Answer Relevancy`, `Context Precision`, `Context Recall`, N=8) |
| Память диалога | PostgreSQL 16 + `langgraph-checkpoint-postgres` (`PostgresSaver`), сохранение состояния сессий по `thread_id` |
| Региональные цены Steam | Приоритет российского Steam (RUB) с автоматическим fallback на US Steam (USD) для недоступных в РФ игр |
| Безопасность ввода | `InputGuardService`: фильтрация prompt injection (RU/EN) и маскирование PII (email, телефон, номер карты) |
| Наблюдаемость | Langfuse Cloud: трейсинг запусков агента, датасет `steam_games_rag_eval_v2` (16 запросов) и эксперимент `qdrant_rerank_ragas_eval` |
| Стек и CI | `uv` (`pyproject.toml`, `uv.lock`), FastAPI, Streamlit, `pytest` (14 тестов), `ruff`, GitHub Actions |

---

## Структура репозитория

```text
steam-discount-agent/
├── .github/workflows/ci.yml
├── data/
│   ├── games_kb.json
│   └── rag_eval_dataset.json
├── docs/
│   ├── screenshots/
│   ├── use_case.drawio
│   ├── use_case.png
│   ├── architecture_c4.drawio
│   ├── architecture_c4.png
│   ├── agent_workflow.drawio
│   ├── agent_workflow.png
│   ├── rag_metrics.png
│   ├── eval_report.json
│   └── demo_run.json
├── scripts/
│   ├── index_qdrant.py
│   ├── run_eval.py
│   └── run_demo.py
├── src/
│   ├── config.py
│   ├── domain/models.py
│   ├── infrastructure/
│   ├── repositories/
│   ├── services/
│   ├── tools/game_tools.py
│   ├── api/
│   └── ui/app.py
├── tests/
├── docker-compose.yml
├── Makefile
├── pyproject.toml
├── uv.lock
└── .env.example
```

---

## Use Case и архитектура системы

### 1. Сценарии использования (Use Case)

Пользователь взаимодействует с системой через три основных сценария: диалог с AI-агентом (с обязательной проверкой безопасности ввода и опциональными инструментами подбора игр, проверки цен и просмотра источников), управление вишлистом скидок и прямой поиск по базе игр.

![Use Case Diagram](docs/use_case.png)

### 2. Контейнерная архитектура (C4 Container)

Система разделена на четыре контейнера и изолированные внешние интеграции: клиентский интерфейс Streamlit обращается по HTTP/JSON к бэкенду FastAPI, который работает с векторной БД Qdrant, реляционной БД PostgreSQL 16, LLM GigaChat-2, API Steam/CheapShark и Langfuse Cloud.

![C4 Container Diagram](docs/architecture_c4.png)

Слои приложения внутри бэкенда:
- **Presentation (`src/api/`, `src/ui/`)**: HTTP-роутеры FastAPI, Pydantic-схемы, DI-контейнер и клиентский интерфейс Streamlit.
- **Services (`src/services/`)**: `SteamAgentService`, `InputGuardService`, `RagService`, `WishlistService`, клиенты Steam Store API и CheapShark API.
- **Tool Adapters (`src/tools/`)**: 4 `@tool`-адаптера поверх сервисов и `ContextVar`-буфер для передачи чанков в ответ API.
- **Domain (`src/domain/`)**: датаклассы предметной области (`GameChunk`, `SteamGamePrice`, `DealHistory`, `WishlistItem`, `DiscountAlertEvent`, `AgentTurnResult`).
- **Repositories & Infrastructure (`src/repositories/`, `src/infrastructure/`)**: доступ к Qdrant и PostgreSQL, `PostgresSaver`, Langfuse и `loguru`.

### 3. Граф выполнения агента (LangGraph Workflow)

Каждый запрос пользователя проходит входной фильтр `InputGuardService`, подгружает состояние диалога из `PostgresSaver` и поступает в цикл ReAct на базе `GigaChat-2`. При необходимости вызова инструмента запрос проходит через middleware логирования `@wrap_tool_call`, после чего результат возвращается в LLM, а финальное состояние и трейс сохраняются в PostgreSQL и Langfuse.

![LangGraph Agent Workflow](docs/agent_workflow.png)

---

## Инструменты агента и защита ввода

1. **`search_games_kb(query, top_k)`** - векторный поиск в Qdrant (`intfloat/multilingual-e5-small`, top-12 кандидатов) с последующим Cross-Encoder реранкингом (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`) и отсечением шума по порогу релевантности.
2. **`search_steam_game(title)`** - запрос к Steam Store API (`storesearch` + `appdetails`) с точным сопоставлением названия. Возвращает цену в рублях (российский Steam) или в USD, если игра недоступна в РФ, процент скидки, `appid` и ссылку.
3. **`check_price_history(title)`** - запрос к CheapShark API для проверки исторического минимума цены (all-time low) и рекомендации к покупке.
4. **`manage_wishlist(action, game_title, target_price, currency)`** - операции `add`, `list`, `remove` и `check_alerts` поверх таблиц PostgreSQL `wishlist_alerts` и `discount_notifications`.
5. **`InputGuardService`** - блокирует попытки prompt injection и раскрытия секретов, маскирует PII (`[EMAIL_MASKED]`, `[PHONE_MASKED]`, `[CARD_MASKED]`) до вызова LLM.

---

## Оценка векторного поиска и RAGAS

Оценка выполнена скриптом `scripts/run_eval.py` на 16 перефразированных русскоязычных запросах (12 одиночных и 4 multi-relevant; отчет в [docs/eval_report.json](docs/eval_report.json)).

### Качество извлечения (IR-метрики, N=16)

| Конфигурация | Hit@1 | Hit@3 | Recall@3 | MRR@5 | NDCG@5 | Среднее время / запрос |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Qdrant Dense (`intfloat/multilingual-e5-small`) | 0.8125 | 0.8750 | 0.8542 | 0.8583 | 0.8724 | 314.7 мс |
| **Qdrant + Cross-Encoder (`mmarco-mMiniLMv2-L12-H384-v1`)** | **0.9375** | **1.0000** | **0.9792** | **0.9688** | **0.9573** | **746.2 мс** |
| Прирост от реранкинга | **+0.1250** | **+0.1250** | **+0.1250** | **+0.1105** | **+0.0849** | +431.5 мс |

### Оценка RAGAS (GigaChat-2 judge, N=8)

| Метрика RAGAS | Значение | Комментарий |
| :--- | :---: | :--- |
| **Faithfulness** | **0.9875** | Ответы опираются на извлеченные чанки Qdrant без выдуманных фактов |
| **Answer Relevancy** | **0.8504** | Ответы соответствуют формулировке запроса пользователя |
| **Context Precision** | **0.6667** | При `top_k=3` для одиночных запросов рядом с целевой игрой передаются 2 вспомогательные карточки |
| **Context Recall** | **1.0000** | Все эталонные факты присутствуют в извлеченном контексте |

![График метрик качества векторного поиска и RAGAS](docs/rag_metrics.png)

Пример лога извлечения чанков:

```text
[RAG / Qdrant + Cross-Encoder] Запрос: 'Посоветуй мрачную сюжетную RPG с открытым миром, зельеварением и заказами на монстров' -> извлечено 5 чанков:
  [chunk #1] doc_id=witcher3 | title='The Witcher 3: Wild Hunt' | score=0.8865 | preview='The Witcher 3: Wild Hunt - масштабная сюжетная RPG в сеттинге темного славянского фэнтези с огр...'
  [chunk #2] doc_id=elden_ring | title='ELDEN RING' | score=0.6579 | preview='ELDEN RING - хардкорная action-RPG от FromSoftware в мрачном фэнтезийном мире Междуземья, созда...'
  [chunk #3] doc_id=valheim | title='Valheim' | score=0.0384 | preview='Valheim - кооперативный симулятор выживания в скандинавском сеттинге викингов для 1-10 игроков....'
```

---

## Многоходовой диалог и память PostgreSQL

Скрипт `scripts/run_demo.py` выполняет 5 последовательных ходов в одной сессии (`thread_id`, полный лог в [docs/demo_run.json](docs/demo_run.json)). На ходах 2-4 игра не называется повторно («первая рекомендованная игра», «ее», «эту игру») - агент восстанавливает контекст из PostgreSQL (`langgraph-checkpoint-postgres`, сохранено 27 записей в `checkpoints`):

| Ход | Запрос пользователя | Выбранный инструмент | Результат |
| :---: | :--- | :--- | :--- |
| 1 | Посоветуй динамичный изометрический рогалик по древнегреческой мифологии... | `search_games_kb` | Извлечены чанки Qdrant (`Hades`), ответ сформирован по базе знаний |
| 2 | Сколько сейчас стоит первая рекомендованная игра в Steam? | `search_steam_game` | Из памяти восстановлен `Hades`; получена актуальная цена и скидка `-75%` |
| 3 | Проверь ее исторический минимум цены и скажи, стоит ли покупать прямо сейчас. | `check_price_history` | CheapShark API подтвердил исторический минимум `$6.24` и выдал рекомендацию |
| 4 | Добавь эту игру в мой вишлист и проверь скидки по вишлисту. | `manage_wishlist` (`add`, `check_alerts`) | Игра добавлена в `wishlist_alerts`, сработал алерт и записан в `discount_notifications` |
| 5 | Покажи весь мой текущий вишлист. | `manage_wishlist` (`list`) | Возвращен список отслеживаемых игр из PostgreSQL |

---

## Трейсинг и датасет в Langfuse Cloud

- Запуски агента трейсятся через `langfuse.langchain.CallbackHandler` с тегами `["steam-discount-agent", "langgraph"]` и привязкой `langfuse_session_id` (`thread_id`).
- В раздел **Datasets** загружен датасет `steam_games_rag_eval_v2` (16 запросов) и выполнен эксперимент `qdrant_rerank_ragas_eval` с 9 метриками (`hit_at_1`, `hit_at_3`, `recall_at_3`, `mrr_at_5`, `ndcg_at_5`, `ragas_faithfulness`, `ragas_answer_relevancy`, `ragas_context_precision`, `ragas_context_recall`).

---

## Быстрый старт

### 1. Окружение

```bash
cp .env.example .env
# Заполните GIGACHAT_CREDENTIALS, LANGFUSE_PUBLIC_KEY и LANGFUSE_SECRET_KEY в .env
```

### 2. Инфраструктура и зависимости

```bash
docker compose up -d
uv sync --group dev
```

Сервисы Docker Compose:
- PostgreSQL 16: `127.0.0.1:5434` (`steam_agent_db`)
- Qdrant v1.13.4: `http://127.0.0.1:6333` (дашборд: `http://127.0.0.1:6333/dashboard`)

### 3. Индексация, оценка и демо-прогон

```bash
uv run python scripts/index_qdrant.py
uv run python scripts/run_eval.py
uv run python scripts/run_demo.py
```

### 4. Запуск FastAPI и Streamlit UI

```bash
# Терминал 1: REST API (Swagger: http://127.0.0.1:8000/docs)
uv run uvicorn src.api.app:app --host 127.0.0.1 --port 8000 --reload

# Терминал 2: Веб-интерфейс (http://localhost:8501)
uv run streamlit run src/ui/app.py --server.port 8501
```

### 5. Линтер и тесты

```bash
uv run ruff check src tests scripts
uv run pytest -v
```

---

## Скриншоты работы системы

### Веб-интерфейс Streamlit: чат, выбор инструмента и источники из Qdrant

На запрос по подбору мрачной RPG агент автоматически выбрал инструмент `search_games_kb`, извлек карточки из Qdrant (`The Witcher 3: Wild Hunt` с релевантностью `97.0%`) и сформировал ответ строго на основе найденных данных. В боковой панели отображается актуальный статус API, PostgreSQL, Qdrant (24 игры) и Langfuse.

![Чат с AI-агентом и раскрытые логи инструментов и чанков](docs/screenshots/ui_chat_rag.png)

### Веб-интерфейс Streamlit: вишлист и отслеживание скидок

Вкладка вишлиста позволяет добавлять игры с целевой ценой в рублях или долларах и сразу проверяет актуальную стоимость в российском Steam: для `Hades` зафиксирована цена `220 ₽` при целевом пороге `500 ₽` (статус «Выгодная цена»).

![Вишлист и отслеживание скидок в рублях](docs/screenshots/ui_wishlist.png)

### Консольные логи: выбор 4 инструментов, память PostgreSQL и Langfuse

Вывод `loguru` при выполнении 5-ходового сценария `scripts/run_demo.py`: фиксируется вызов каждого инструмента (`[Agent Tool Selected]`), аргументы и время выполнения, сохранение `27` checkpoint-записей в PostgreSQL для сессии `demo-c78a4511`, список всех 4 задействованных инструментов и отправка трейсов в Langfuse.

![Логи выполнения 5-ходового диалога](docs/screenshots/console_logs.png)

### Langfuse Cloud: список трейсов и детализация вызова агента

Таблица трейсов LangGraph в Langfuse Cloud отражает историю всех запусков агента по пользовательским запросам, а детальное дерево конкретного запуска показывает цепочку `LangGraph`, вызовов `GigaChat`, инструмента `manage_wishlist`, подключенный список всех 4 инструментов и `13` сообщений истории диалога из PostgreSQL.

![Список трейсов LangGraph в Langfuse Cloud](docs/screenshots/langfuse_traces_list.png)

![Детализация трейса: GigaChat-2, 4 инструмента и история диалога](docs/screenshots/langfuse_trace_detail.png)

### Langfuse Cloud: оценочный датасет и эксперимент IR + RAGAS

Результаты эксперимента `qdrant_rerank_ragas_eval` по датасету `steam_games_rag_eval_v2` (16 запросов) в Langfuse Cloud: агрегированные метрики качества извлечения (`hit_at_1 = 0.94`, `hit_at_3 = 1.00`, `recall_at_3 = 0.98`, `mrr_at_5 = 0.97`, `ndcg_at_5 = 0.96`) и 4 метрики RAGAS (`faithfulness = 0.99`, `answer_relevancy = 0.85`, `context_precision = 0.67`, `context_recall = 1.00`).

![Эксперимент qdrant_rerank_ragas_eval в Langfuse Cloud](docs/screenshots/langfuse_dataset_ragas.png)

### Qdrant Dashboard: коллекция карточек игр и граф векторной близости

В дашборде Qdrant показана проиндексированная коллекция `steam_games_kb` с полным payload карточки (`doc_id`, `steam_appid`, жанры, отзывы, описание), а также граф семантической близости векторов вокруг выбранного узла `The Witcher 3: Wild Hunt` (`id = 1`).

![Коллекция steam_games_kb в Qdrant Dashboard](docs/screenshots/qdrant_dashboard.png)

![Граф ближайших соседей в векторном пространстве Qdrant](docs/screenshots/qdrant_graph.png)
