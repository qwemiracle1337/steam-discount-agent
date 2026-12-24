import os
import uuid

import httpx
import pandas as pd
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="Steam Discount Agent",
    page_icon="🎮",
    layout="wide",
)


def api_get(path: str, params: dict | None = None, timeout: float = 15.0):
    with httpx.Client(base_url=API_BASE_URL, timeout=timeout) as client:
        resp = client.get(path, params=params)
        resp.raise_for_status()
        return resp.json()


def api_post(path: str, json_body: dict | None = None, params: dict | None = None, timeout: float = 90.0):
    with httpx.Client(base_url=API_BASE_URL, timeout=timeout) as client:
        resp = client.post(path, json=json_body, params=params)
        resp.raise_for_status()
        return resp.json()


def api_delete(path: str, params: dict | None = None, timeout: float = 15.0):
    with httpx.Client(base_url=API_BASE_URL, timeout=timeout) as client:
        resp = client.delete(path, params=params)
        resp.raise_for_status()
        return resp.json()


if "thread_id" not in st.session_state:
    st.session_state.thread_id = f"session-{uuid.uuid4().hex[:8]}"
if "messages" not in st.session_state:
    st.session_state.messages = []


with st.sidebar:
    st.title("Steam Discount Agent")
    st.caption("LangGraph + Qdrant + PostgreSQL + Langfuse")

    st.subheader("Сессия диалога (PostgreSQL)")
    thread_input = st.text_input("Thread ID", value=st.session_state.thread_id)
    if thread_input.strip() and thread_input != st.session_state.thread_id:
        st.session_state.thread_id = thread_input.strip()
        st.session_state.messages = []

    if st.button("Новая сессия", use_container_width=True):
        st.session_state.thread_id = f"session-{uuid.uuid4().hex[:8]}"
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.subheader("Статус инфраструктуры")
    try:
        health = api_get("/health", timeout=5.0)
        st.markdown(f"- **API:** {'OK' if health['status'] == 'ok' else 'Degraded'}")
        st.markdown(f"- **PostgreSQL 16:** {'OK' if health['postgres'] else 'OFF'}")
        st.markdown(
            f"- **Qdrant:** {'OK' if health['qdrant'] else 'OFF'} "
            f"({health['qdrant_points']} карточек)"
        )
        st.markdown(f"- **Langfuse:** {'ON' if health['langfuse_enabled'] else 'OFF'}")
    except Exception as exc:
        st.error(f"FastAPI недоступен ({API_BASE_URL}): {exc}")

    st.divider()
    st.markdown(
        "**Примеры запросов:**\n"
        "- Посоветуй мрачную хардкорную RPG с открытым миром\n"
        "- Сколько сейчас стоит первая игра в Steam?\n"
        "- Проверь ее исторический минимум цены\n"
        "- Добавь ее в вишлист с целевой ценой 40 долларов\n"
        "- Проверь скидки по моему вишлисту"
    )


tab_chat, tab_wishlist, tab_rag = st.tabs(
    ["Чат с агентом", "Вишлист и скидки", "Векторный поиск (Qdrant)"]
)

with tab_chat:
    st.header("AI-агент подбора игр и мониторинга скидок")
    st.caption(
        f"Активный thread_id: `{st.session_state.thread_id}` "
        "(история диалога сохраняется в PostgreSQL через langgraph-checkpoint-postgres)"
    )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                tools = msg.get("tools_called") or []
                chunks = msg.get("retrieved_chunks") or []
                meta_cols = st.columns(3)
                meta_cols[0].caption(f"Инструментов вызвано: {len(tools)}")
                meta_cols[1].caption(f"Чанков Qdrant: {len(chunks)}")
                meta_cols[2].caption(f"Latency: {msg.get('latency_ms', 0)} ms")

                if tools:
                    with st.expander(f"Выбранные инструменты ({len(tools)})", expanded=False):
                        for idx, tc in enumerate(tools, start=1):
                            st.markdown(f"**{idx}. `{tc['tool_name']}`**")
                            st.json(tc["arguments"])
                            st.caption(f"Результат: {tc['result_preview']}")

                if chunks:
                    with st.expander(f"Извлеченные чанки Qdrant ({len(chunks)})", expanded=False):
                        for idx, ch in enumerate(chunks, start=1):
                            st.markdown(
                                f"**#{idx} {ch['title']}** (`{ch['doc_id']}`, "
                                f"score={ch['score']:.4f}, base=${ch['base_price_usd']:.2f})"
                            )
                            st.write(ch["content"])

    user_prompt = st.chat_input("Напишите запрос агенту (подбор игр, цены Steam, вишлист)...")
    if user_prompt:
        st.session_state.messages.append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        with st.chat_message("assistant"):
            with st.spinner("Агент анализирует запрос и вызывает инструменты..."):
                try:
                    resp = api_post(
                        "/chat",
                        json_body={
                            "message": user_prompt,
                            "thread_id": st.session_state.thread_id,
                            "user_id": "streamlit-user",
                        },
                    )
                    st.markdown(resp["answer"])
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": resp["answer"],
                            "tools_called": resp.get("tools_called", []),
                            "retrieved_chunks": resp.get("retrieved_chunks", []),
                            "latency_ms": resp.get("latency_ms", 0.0),
                        }
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Ошибка при обращении к агенту: {exc}")


with tab_wishlist:
    st.header("Вишлист и уведомления о скидках (PostgreSQL)")

    col_add, col_actions = st.columns([2, 1])
    with col_add:
        with st.form("add_wishlist_form", clear_on_submit=True):
            c1, c2 = st.columns([2, 1])
            game_title = c1.text_input("Название игры в Steam", placeholder="Hades")
            target_price = c2.number_input("Целевая цена (USD)", min_value=0.0, max_value=300.0, value=15.0, step=1.0)
            submitted = st.form_submit_button("Добавить в вишлист")
            if submitted and game_title.strip():
                try:
                    added = api_post(
                        "/wishlist",
                        json_body={
                            "game_title": game_title.strip(),
                            "target_price_usd": float(target_price),
                        },
                    )
                    st.success(
                        f"Добавлено: {added['game_title']} (цель <= ${added['target_price_usd']:.2f})"
                    )
                except Exception as exc:
                    st.error(f"Не удалось добавить игру: {exc}")

    with col_actions:
        st.write("")
        st.write("")
        if st.button("Проверить скидки сейчас", type="primary", use_container_width=True):
            with st.spinner("Проверяем актуальные цены Steam и CheapShark..."):
                try:
                    res = api_post("/wishlist/check-alerts")
                    if res["triggered_count"] > 0:
                        for al in res["alerts"]:
                            st.success(al["message"])
                    else:
                        st.info("Пока ни одна игра не опустилась ниже целевой цены.")
                except Exception as exc:
                    st.error(f"Ошибка проверки скидок: {exc}")

    st.subheader("Отслеживаемые игры")
    try:
        items = api_get("/wishlist")
        if items:
            df = pd.DataFrame(items)[
                ["id", "game_title", "steam_appid", "target_price_usd", "last_checked_price_usd"]
            ]
            st.dataframe(df, use_container_width=True, hide_index=True)

            del_title = st.selectbox("Удалить игру из вишлиста", [it["game_title"] for it in items])
            if st.button("Удалить выбранную"):
                api_delete(f"/wishlist/{del_title}")
                st.rerun()
        else:
            st.info("Вишлист пуст. Добавьте игру выше или через чат с агентом.")
    except Exception as exc:
        st.error(f"Не удалось загрузить вишлист: {exc}")

    st.subheader("История сработавших алертов")
    try:
        notifs = api_get("/wishlist/notifications", params={"limit": 15})
        if notifs:
            st.dataframe(
                pd.DataFrame(notifs)[
                    ["created_at", "game_title", "observed_price_usd", "target_price_usd", "discount_percent", "message"]
                ],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.caption("Сработавших уведомлений пока нет.")
    except Exception as exc:
        st.error(f"Не удалось загрузить историю алертов: {exc}")


with tab_rag:
    st.header("Прямой тест векторного поиска в Qdrant")
    rag_query = st.text_input(
        "Поисковый запрос",
        value="кооперативный шутер про доставку грузов или выживание с друзьями",
    )
    top_k = st.slider("Количество чанков (top_k)", min_value=1, max_value=8, value=3)
    if st.button("Найти в Qdrant", type="primary"):
        try:
            res = api_post("/rag/search", json_body={"query": rag_query, "top_k": top_k})
            for idx, ch in enumerate(res["chunks"], start=1):
                with st.container(border=True):
                    st.markdown(
                        f"**#{idx} {ch['title']}** | `doc_id={ch['doc_id']}` | "
                        f"**cosine score = {ch['score']:.4f}** | base `${ch['base_price_usd']:.2f}`"
                    )
                    st.caption(f"Жанры: {', '.join(ch['genres'])} | Отзывы: {ch['review_summary']}")
                    st.write(ch["content"])
        except Exception as exc:
            st.error(f"Ошибка векторного поиска: {exc}")
