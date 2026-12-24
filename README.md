# Steam Discount Agent

AI-агент для подбора игр в Steam, проверки актуальных скидок и исторических минимумов цен, а также управления вишлистом уведомлений. Проект объединяет оба направления зачетного задания (мультиинструментальный агент и векторный поиск RAG) с лучшими практиками курса (Cross-Encoder реранкинг, оценка RAGAS, защита от prompt injection и PII, память PostgreSQL и трейсинг Langfuse Cloud) в едином приложении со слоистой архитектурой, REST API на FastAPI и веб-интерфейсом на Streamlit.

## Содержание

- [Возможности и соответствие требованиям](#возможности-и-соответствие-требованиям)
- [Use Case, архитектура (C4 Container) и граф работы агента](#use-case-архитектура-c4-container-и-граф-работы-агента)
- [Структура репозитория](#структура-репозитория)
- [Инструменты агента и защита ввода](#инструменты-агента-и-защита-ввода)
- [Векторный поиск Qdrant, Cross-Encoder реранкинг и оценка RAGAS](#векторный-поиск-qdrant-cross-encoder-реранкинг-и-оценка-ragas)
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
| Векторная БД и Advanced RAG | Docker-контейнер **Qdrant v1.13.4** (`steam_games_kb`, 24 карточки игр, `intfloat/multilingual-e5-small`) + двухэтапный **Cross-Encoder реранкинг** (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`) |
| Логирование чанков и использование данных БД в ответе | `RagService.search_games` логирует `doc_id`, `title`, `score` и превью каждого чанка; извлеченные чанки передаются в ответ API и раскрываются в UI |
| Метрики качества извлечения и RAGAS | Сравнение Qdrant Dense и Qdrant + Cross-Encoder по `Hit@1`, `Hit@3`, `Recall@3`, `MRR@5`, `NDCG@5` (N=16) + end-to-end оценка **RAGAS** (`Faithfulness`, `Answer Relevancy`, `Context Precision`, `Context Recall`) |
| Память диалога | **PostgreSQL 16** + `langgraph-checkpoint-postgres` (`PostgresSaver`), история сохраняется между ходами по `thread_id` |
| Безопасность агента (Agent Guards) | `InputGuardService` блокирует попытки prompt injection (RU/EN) и маскирует PII (email, телефон, номер карты) до вызова LLM |
| Трейсинг и датасет в Langfuse | Интеграция с **Langfuse Cloud**: трейсинг запусков через `CallbackHandler`, датасет `steam_games_rag_eval_v2` (16 items) и эксперимент `qdrant_rerank_ragas_eval` с 9 метриками (IR + RAGAS) |
| Управление зависимостями, интерфейс и CI | Современный пакетный менеджер **`uv`** (`pyproject.toml` + `uv.lock`), **FastAPI** + **Streamlit UI**, `pytest` (14 тестов), `ruff`, GitHub Actions CI |

---

## Use Case, архитектура (C4 Container) и граф работы агента

### 1. Сценарии использования (UML Use Case)

Диаграмма отражает основные сценарии работы пользователя и инженера с системой по стандарту UML 2.5 (исходник draw.io: [docs/use_case.drawio](docs/use_case.drawio)):

![UML Use Case Diagram](docs/use_case.png)

### 2. Контейнерная архитектура (C4 Model, Level 2)

Диаграмма отражает границы системы в Docker Compose, слои бэкенда, базы данных, протоколы обмена и внешние API (исходник draw.io: [docs/architecture_c4.drawio](docs/architecture_c4.drawio)):

![C4 Container Diagram](docs/architecture_c4.png)

Слои внутри `FastAPI Backend & Agent Core`:
- **Presentation (`src/api/`, `src/ui/`)**: тонкие HTTP-роутеры FastAPI, Pydantic-схемы, DI-контейнер и клиентский веб-интерфейс Streamlit.
- **Services (`src/services/`)**: оркестрация агента (`SteamAgentService`), входная защита (`InputGuardService`), векторный поиск и реранкинг (`RagService`), логика вишлиста (`WishlistService`), клиенты Steam Store API и CheapShark API.
- **Tool Adapters (`src/tools/`)**: 4 тонких `@tool`-адаптера LangChain поверх сервисного слоя и per-turn буфер `ContextVar` для возврата чанков в API/UI.
- **Domain (`src/domain/`)**: чистые датаклассы предметной области (`GameChunk`, `SteamGamePrice`, `DealHistory`, `WishlistItem`, `DiscountAlertEvent`, `AgentTurnResult`).
- **Repositories & Infrastructure (`src/repositories/`, `src/infrastructure/`)**: доступ к Qdrant и PostgreSQL, `PostgresCheckpointerManager`, Langfuse client и настройка логирования `loguru`.

### 3. Граф выполнения и маршрутизации инструментов (LangGraph Workflow)

Схема описывает жизненный цикл одного хода агента в стиле workflow-графов (защитный фильтр, загрузка памяти PostgreSQL, цикл ReAct, middleware логирования инструментов и отправка трейса в Langfuse; исходник draw.io: [docs/agent_workflow.drawio](docs/agent_workflow.drawio)):

![LangGraph Agent Workflow](docs/agent_workflow.png)

---

## Структура репозитория

```text
steam-discount-agent/
├── .github/workflows/ci.yml      # GitHub Actions: ruff + pytest (uv)
├── data/
│   ├── games_kb.json             # 24 структурированные карточки игр Steam для Qdrant
│   └── rag_eval_dataset.json     # 16 перефразированных запросов (12 single + 4 multi-relevant)
├── docs/
│   ├── use_case.drawio           # Исходник диаграммы UML Use Case (draw.io)
│   ├── use_case.png              # Экспорт UML Use Case
│   ├── architecture_c4.drawio    # Исходник диаграммы C4 Container (draw.io)
│   ├── architecture_c4.png       # Экспорт C4 Container
│   ├── agent_workflow.drawio     # Исходник workflow-графа агента (draw.io)
│   ├── agent_workflow.png        # Экспорт графа агента
│   ├── rag_metrics.png           # Сводный график: Dense vs Cross-Encoder и RAGAS
│   ├── eval_report.json          # Полный отчет IR + RAGAS по каждому запросу
│   └── demo_run.json             # Лог 5-ходового живого прогона агента
├── scripts/
│   ├── index_qdrant.py           # Индексация базы знаний игр в Qdrant
│   ├── run_eval.py               # Оценка Dense vs Reranker + RAGAS + выгрузка в Langfuse
│   └── run_demo.py               # Многоходовая демонстрация всех 4 инструментов и памяти
├── src/
│   ├── config.py                 # Настройки приложения (Pydantic BaseSettings)
│   ├── domain/models.py          # Доменные сущности
│   ├── infrastructure/           # Logging, PostgresCheckpointerManager, Langfuse client
│   ├── repositories/             # QdrantGameRepository, PostgresWishlistRepository
│   ├── services/                 # Agent, InputGuard, RAG+Reranker, Wishlist, Steam/CheapShark
│   ├── tools/game_tools.py       # 4 инструмента агента
│   ├── api/                      # FastAPI приложение, роутеры, схемы и DI
│   └── ui/app.py                 # Веб-интерфейс Streamlit
├── tests/                        # 14 юнит-тестов (RAG-метрики, Guard, Wishlist, FastAPI)
├── docker-compose.yml            # PostgreSQL 16 (:5434) + Qdrant v1.13.4 (:6333)
├── Makefile                      # Команды запуска и проверки
├── pyproject.toml                # Спецификация проекта, зависимостей (uv), ruff и pytest
├── uv.lock                       # Детерминированный lock-файл зависимостей (аналог poetry.lock)
└── .env.example                  # Шаблон переменных окружения
```

---

## Инструменты агента и защита ввода

Агент оснащен 4 инструментами и защитным слоем `InputGuardService`:

1. **`search_games_kb(query, top_k)`** - двухэтапный поиск по коллекции `steam_games_kb` в Qdrant (`intfloat/multilingual-e5-small`, top-10 кандидатов) с последующим Cross-Encoder реранкингом (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`).
2. **`search_steam_game(title)`** - запрос к публичному Steam Store API (`storesearch` + `appdetails`) с приоритетом точного совпадения названия. Возвращает цену в USD, процент скидки, `appid` и ссылку.
3. **`check_price_history(title)`** - запрос к CheapShark API для проверки исторического минимума цены (all-time low) и формирования рекомендации к покупке.
4. **`manage_wishlist(action, game_title, target_price_usd)`** - операции `add`, `list`, `remove` и `check_alerts` поверх таблиц PostgreSQL `wishlist_alerts` и `discount_notifications`.
5. **`InputGuardService`** - проверяет пользовательский ввод до вызова LLM: блокирует попытки prompt injection и запроса системного промпта/секретов, а также маскирует PII (`[EMAIL_MASKED]`, `[PHONE_MASKED]`, `[CARD_MASKED]`).

---

## Векторный поиск Qdrant, Cross-Encoder реранкинг и оценка RAGAS

Оценка выполнена скриптом `scripts/run_eval.py` на 16 перефразированных русскоязычных запросах (12 одиночных и 4 multi-relevant, где релевантны 2-3 игры, чтобы `Hit@3` и `Recall@3` честно различались; полный отчет: [docs/eval_report.json](docs/eval_report.json)).

### 1. Сравнение качества извлечения (IR-метрики, N=16)

| Конфигурация | Hit@1 | Hit@3 | Recall@3 | MRR@5 | NDCG@5 | Среднее время / запрос |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Qdrant Dense (`intfloat/multilingual-e5-small`) | 0.8125 | 0.8750 | 0.8542 | 0.8583 | 0.8724 | 314.7 мс |
| **Qdrant + Cross-Encoder (`mmarco-mMiniLMv2-L12-H384-v1`)** | **0.9375** | **1.0000** | **0.9792** | **0.9688** | **0.9573** | **746.2 мс** |
| Прирост от реранкинга | **+0.1250** | **+0.1250** | **+0.1250** | **+0.1105** | **+0.0849** | +431.5 мс |

Добавление Cross-Encoder реранкера дало существенный прирост точности (например, в запросе про мрачную RPG с зельеварением и заказами на монстров `The Witcher 3: Wild Hunt` поднялся с 5-го места на 1-е), при контролируемом увеличении задержки на CPU (+431 мс).

### 2. End-to-end оценка RAGAS (GigaChat-2 judge, N=8)

Для проверки, что ответы LLM действительно опираются на извлеченные из Qdrant чанки без галлюцинаций, выполнен расчет 4 метрик **RAGAS** (`ragas==0.4.4`, судья `GigaChat-2`, эмбеддинги `intfloat/multilingual-e5-small`, `max_workers=1`):

| Метрика RAGAS | Значение | Интерпретация |
| :--- | :---: | :--- |
| **Faithfulness** | **0.9875** | Ответы практически полностью основаны на извлеченных чанках Qdrant без выдуманных фактов |
| **Answer Relevancy** | **0.8504** | Ответы точно и развернуто соответствуют формулировке запроса пользователя |
| **Context Precision** | **0.6667** | Ожидаемо ниже 1.0 при фиксированном `top_k=3`, так как для одиночных запросов рядом с целевой игрой в контекст попадают 2 вспомогательные карточки |
| **Context Recall** | **1.0000** | Все факты из эталонных `ground_truth` присутствуют в извлеченных чанках |

![Сводный график качества векторного поиска и RAGAS](docs/rag_metrics.png)

Пример структурированного логирования чанков Qdrant + Cross-Encoder:

```text
[RAG / Qdrant + Cross-Encoder] Запрос: 'Посоветуй мрачную сюжетную RPG с открытым миром, зельеварением и заказами на монстров' -> извлечено 5 чанков:
  [chunk #1] doc_id=witcher3 | title='The Witcher 3: Wild Hunt' | score=0.8865 | preview='The Witcher 3: Wild Hunt - масштабная сюжетная RPG в сеттинге темного славянского фэнтези с огр...'
  [chunk #2] doc_id=elden_ring | title='ELDEN RING' | score=0.6579 | preview='ELDEN RING - хардкорная action-RPG от FromSoftware в мрачном фэнтезийном мире Междуземья, созда...'
  [chunk #3] doc_id=valheim | title='Valheim' | score=0.0384 | preview='Valheim - кооперативный симулятор выживания в скандинавском сеттинге викингов для 1-10 игроков....'
```

---

## Демонстрация многоходового диалога и памяти PostgreSQL

Скрипт `scripts/run_demo.py` выполняет 5 последовательных ходов в рамках одной сессии (`thread_id='demo-31ca42a7'`, полный лог в [docs/demo_run.json](docs/demo_run.json)). На ходах 2-4 пользователь не называет игру явно ("первая рекомендованная игра", "ее", "эту игру"), а агент восстанавливает контекст из PostgreSQL (`langgraph-checkpoint-postgres`, сохранено **27 записей** в таблице `checkpoints`):

| Ход | Запрос пользователя | Выбранный инструмент | Ключевой результат |
| :---: | :--- | :--- | :--- |
| 1 | Посоветуй динамичный изометрический рогалик по древнегреческой мифологии... | `search_games_kb` | Извлечены 3 чанка из Qdrant (`Hades`, `score=0.8691`), ответ сформирован строго по базе знаний |
| 2 | Сколько сейчас стоит первая рекомендованная игра в Steam? | `search_steam_game` | Из памяти восстановлен `Hades`; Steam Store API вернул `$6.24` (`-75%` от `$24.99`) |
| 3 | Проверь ее исторический минимум цены и скажи, стоит ли покупать прямо сейчас. | `check_price_history` | CheapShark API подтвердил исторический минимум `$6.24` и выдал рекомендацию к покупке |
| 4 | Добавь эту игру в мой вишлист с целевой ценой 30 долларов, а затем проверь скидки... | `manage_wishlist` (`add`), `manage_wishlist` (`check_alerts`) | Игра добавлена в PostgreSQL (`wishlist_alerts`), сработал алерт (`$6.24 <= $30.00`, `-75%`), уведомление записано в `discount_notifications` |
| 5 | Покажи весь мой текущий вишлист. | `manage_wishlist` (`list`) | Возвращен актуальный список отслеживаемых игр из PostgreSQL |

---

## Трейсинг и датасет в Langfuse Cloud

- Все запуски агента трейсятся в Langfuse Cloud через `langfuse.langchain.CallbackHandler` с метаданными `langfuse_session_id` (`thread_id`), `langfuse_user_id` и тегами `["steam-discount-agent", "langgraph"]`.
- В раздел **Datasets** загружен оценочный датасет **`steam_games_rag_eval_v2`** (16 items) и выполнен эксперимент **`qdrant_rerank_ragas_eval`** с фиксацией 9 метрик на элемент: `hit_at_1`, `hit_at_3`, `recall_at_3`, `mrr_at_5`, `ndcg_at_5`, `ragas_faithfulness`, `ragas_answer_relevancy`, `ragas_context_precision`, `ragas_context_recall`.

---

## Быстрый старт

Проект использует **`uv`** (`pyproject.toml` + `uv.lock`) для воспроизводимой установки зависимостей (современная замена связки `poetry` / `requirements.txt`, совместимая со стандартом PEP 621).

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

### 3. Индексация Qdrant, оценка IR + RAGAS и демо-прогон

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

Сюда будут добавлены скриншоты Langfuse Cloud (Traces и Datasets/Experiments), Qdrant Dashboard и интерфейса Streamlit (`docs/screenshots/`).
