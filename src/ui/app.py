import os
import uuid
from urllib.parse import quote

import httpx
import pandas as pd
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="Steam Discount Agent",
    page_icon="🎮",
    layout="wide",
)


def fmt_price(value: float | None, currency: str = "RUB") -> str:
    if value is None:
        return "н/д"
    cur = (currency or "RUB").upper()
    if cur == "RUB":
        return f"{value:.0f} ₽" if float(value).is_integer() else f"{value:.2f} ₽"
    if cur == "USD":
        return f"${value:.2f}"
    return f"{value:.2f} {cur}"


def api_get(path: str, params: dict | None = None, timeout: float = 15.0):
    with httpx.Client(base_url=API_BASE_URL, timeout=timeout) as client:
        resp = client.get(path, params=params)
        resp.raise_for_status()
        return resp.json()


def api_post(
    path: str,
    json_body: dict | None = None,
    params: dict | None = None,
    timeout: float = 90.0,
):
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
    st.caption("Подбор игр, цены Steam и отслеживание скидок")

    st.subheader("Сессия диалога")
    thread_input = st.text_input("ID сессии", value=st.session_state.thread_id)
    if thread_input.strip() and thread_input != st.session_state.thread_id:
        st.session_state.thread_id = thread_input.strip()
        st.session_state.messages = []

    if st.button("Начать новый диалог", use_container_width=True):
        st.session_state.thread_id = f"session-{uuid.uuid4().hex[:8]}"
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.subheader("Состояние сервисов")
    try:
        health = api_get("/health", timeout=5.0)
        st.markdown(f"- **API:** {'OK' if health['status'] == 'ok' else 'Ошибка'}")
        st.markdown(f"- **PostgreSQL:** {'подключен' if health['postgres'] else 'недоступен'}")
        st.markdown(
            f"- **Qdrant:** {'подключен' if health['qdrant'] else 'недоступен'} "
            f"({health['qdrant_points']} игр)"
        )
        st.markdown(f"- **Langfuse:** {'активен' if health['langfuse_enabled'] else 'выключен'}")
    except Exception as exc:
        st.error(f"Бэкенд недоступен ({API_BASE_URL}): {exc}")

    st.divider()
    st.markdown(
        "**Примеры запросов:**\n"
        "- Посоветуй мрачную сюжетную RPG с открытым миром\n"
        "- Сколько сейчас стоит эта игра в Steam?\n"
        "- Проверь ее исторический минимум цены\n"
        "- Добавь Hades в вишлист до 400 рублей\n"
        "- Проверь скидки по моему вишлисту"
    )


tab_chat, tab_wishlist, tab_rag = st.tabs(
    ["Чат с агентом", "Вишлист и скидки", "Поиск по базе игр"]
)

with tab_chat:
    st.header("Чат с AI-агентом")
    st.caption(f"Сессия: `{st.session_state.thread_id}` (история диалога сохраняется автоматически)")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                tools = msg.get("tools_called") or []
                chunks = msg.get("retrieved_chunks") or []
                meta_cols = st.columns(3)
                meta_cols[0].caption(f"Инструментов вызвано: {len(tools)}")
                meta_cols[1].caption(f"Найдено карточек: {len(chunks)}")
                meta_cols[2].caption(f"Время ответа: {msg.get('latency_ms', 0)} мс")

                if tools:
                    with st.expander(f"Выбранные инструменты ({len(tools)})", expanded=False):
                        for idx, tc in enumerate(tools, start=1):
                            st.markdown(f"**{idx}. `{tc['tool_name']}`**")
                            st.json(tc["arguments"])
                            st.caption(f"Результат: {tc['result_preview']}")

                if chunks:
                    with st.expander(f"Источники ответа из базы ({len(chunks)})", expanded=False):
                        for idx, ch in enumerate(chunks, start=1):
                            rel_pct = round(ch["score"] * 100, 1)
                            st.markdown(
                                f"**#{idx} {ch['title']}** (`{ch['doc_id']}`, "
                                f"релевантность {rel_pct}%)"
                            )
                            st.write(ch["content"])

    user_prompt = st.chat_input("Спросите про игры, скидки в Steam или вишлист...")
    if user_prompt:
        st.session_state.messages.append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        with st.chat_message("assistant"):
            with st.spinner("Агент обрабатывает запрос..."):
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
                    st.error(f"Не удалось получить ответ от агента: {exc}")


with tab_wishlist:
    st.header("Вишлист и отслеживание скидок")

    st.subheader("Добавить игру в отслеживание")
    with st.form("add_wishlist_form", clear_on_submit=True):
        c1, c2, c3 = st.columns([3, 1.5, 1])
        game_title = c1.text_input("Название игры в Steam", placeholder="Например: Project Zomboid или Hades")
        currency = c3.selectbox("Валюта", ["RUB", "USD"], index=0)
        default_price = 500.0 if currency == "RUB" else 15.0
        target_price = c2.number_input(
            "Целевая цена",
            min_value=0.0,
            max_value=50000.0,
            value=default_price,
            step=50.0 if currency == "RUB" else 1.0,
        )
        submitted = st.form_submit_button("Добавить в вишлист", type="primary")
        if submitted:
            if not game_title.strip():
                st.warning("Введите название игры.")
            else:
                try:
                    added = api_post(
                        "/wishlist",
                        json_body={
                            "game_title": game_title.strip(),
                            "target_price": float(target_price),
                            "currency": currency,
                        },
                    )
                    cur_txt = fmt_price(added["last_checked_price"], added["currency"])
                    tgt_txt = fmt_price(added["target_price"], added["currency"])
                    st.success(
                        f"Игра «{added['game_title']}» добавлена в вишлист. "
                        f"Текущая цена в Steam: {cur_txt} | Целевая цена: {tgt_txt}."
                    )
                except Exception as exc:
                    st.error(f"Не удалось добавить игру: {exc}")

    st.divider()
    header_col, btn_col = st.columns([3, 1.2])
    header_col.subheader("Отслеживаемые игры")
    refresh_clicked = btn_col.button("Обновить цены вишлиста", use_container_width=True)

    if refresh_clicked:
        with st.spinner("Запрашиваем актуальные цены в Steam..."):
            try:
                res = api_post("/wishlist/check-alerts")
                if res["triggered_count"] > 0:
                    for al in res["alerts"]:
                        st.success(al["message"])
                else:
                    st.info("Цены обновлены. Пока ни одна игра из вишлиста не достигла целевой цены.")
            except Exception as exc:
                st.error(f"Не удалось обновить цены: {exc}")

    try:
        items = api_get("/wishlist")
        if items:
            table_rows = [
                {
                    "Игра": it["game_title"],
                    "Steam AppID": it["steam_appid"] or "-",
                    "Текущая цена": fmt_price(it["last_checked_price"], it["currency"]),
                    "Целевая цена": fmt_price(it["target_price"], it["currency"]),
                    "Статус": (
                        "Выгодная цена"
                        if it["last_checked_price"] is not None
                        and it["last_checked_price"] <= it["target_price"]
                        else "Ожидание скидки"
                    ),
                }
                for it in items
            ]
            st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

            del_c1, del_c2 = st.columns([3, 1])
            del_title = del_c1.selectbox(
                "Удалить игру из списка",
                [it["game_title"] for it in items],
                label_visibility="collapsed",
            )
            if del_c2.button("Удалить выбранную", use_container_width=True):
                api_delete(f"/wishlist/{quote(del_title, safe='')}")
                st.rerun()
        else:
            st.info("Вишлист пока пуст. Добавьте игру в форме выше или попросите об этом агента в чате.")
    except Exception as exc:
        st.error(f"Не удалось загрузить вишлист: {exc}")

    st.subheader("История уведомлений о скидках")
    try:
        notifs = api_get("/wishlist/notifications", params={"limit": 15})
        if notifs:
            notif_rows = [
                {
                    "Время (UTC)": str(n["created_at"])[:19].replace("T", " "),
                    "Игра": n["game_title"],
                    "Цена": fmt_price(n["observed_price"], n.get("currency", "RUB")),
                    "Цель": fmt_price(n["target_price"], n.get("currency", "RUB")),
                    "Скидка": f"-{n['discount_percent']}%" if n["discount_percent"] else "0%",
                    "Сообщение": n["message"],
                }
                for n in notifs
            ]
            st.dataframe(pd.DataFrame(notif_rows), use_container_width=True, hide_index=True)
        else:
            st.caption("Уведомлений о сработавших скидках пока нет.")
    except Exception as exc:
        st.error(f"Не удалось загрузить историю уведомлений: {exc}")


with tab_rag:
    st.header("Поиск по базе знаний игр")
    rag_query = st.text_input(
        "Опишите желаемую игру (жанр, сеттинг, кооператив)",
        value="кооперативный шутер про шахтеров в пещерах",
    )
    c_k, c_thr = st.columns(2)
    top_k = c_k.slider("Максимум результатов", min_value=1, max_value=6, value=3)
    min_score = c_thr.slider(
        "Минимальный порог релевантности",
        min_value=0.0,
        max_value=0.8,
        value=0.15,
        step=0.05,
    )
    if st.button("Найти игры", type="primary"):
        try:
            res = api_post(
                "/rag/search",
                json_body={"query": rag_query, "top_k": top_k, "min_score": min_score},
            )
            chunks = res["chunks"]
            if not chunks:
                st.warning(
                    "Релевантных игр выше заданного порога в базе знаний (24 игры) не найдено. "
                    "Попробуйте уточнить запрос или снизить порог релевантности."
                )
            for idx, ch in enumerate(chunks, start=1):
                rel_pct = round(ch["score"] * 100, 1)
                with st.container(border=True):
                    st.markdown(
                        f"**#{idx} {ch['title']}** | `{ch['doc_id']}` | "
                        f"**Релевантность: {rel_pct}%** (`score={ch['score']:.4f}`)"
                    )
                    st.caption(f"Жанры: {', '.join(ch['genres'])} | Отзывы: {ch['review_summary']}")
                    st.write(ch["content"])
        except Exception as exc:
            st.error(f"Ошибка поиска: {exc}")
