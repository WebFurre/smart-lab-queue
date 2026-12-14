from datetime import datetime, timedelta
import pandas as pd
import plotly.express as px
import streamlit as st
from src.ml_model import train_model, predict_duration

st.set_page_config(
    page_title="Smart Lab Queue | ML-распределитель очереди",
    layout="wide",
)


@st.cache_resource
def get_trained_artifacts():
    return train_model()


model, metrics, eval_df, feature_importance, raw_df = get_trained_artifacts()

if "queue" not in st.session_state:
    st.session_state.queue = [
        {
            "student": "Иванов Алексей",
            "lab_number": 5,
            "complexity": 4,
            "attempts": 2,
            "lines_of_code": 320,
            "professor_strictness": 2,
            "is_end_of_semester": 1,
            "predicted_min": 24.5,
        },
        {
            "student": "Смирнова Мария",
            "lab_number": 3,
            "complexity": 2,
            "attempts": 1,
            "lines_of_code": 140,
            "professor_strictness": 2,
            "is_end_of_semester": 1,
            "predicted_min": 15.2,
        },
        {
            "student": "Петров Дмитрий",
            "lab_number": 7,
            "complexity": 5,
            "attempts": 3,
            "lines_of_code": 480,
            "professor_strictness": 2,
            "is_end_of_semester": 1,
            "predicted_min": 31.8,
        },
    ]

if "queue_start_time" not in st.session_state:
    st.session_state.queue_start_time = datetime.now().replace(second=0, microsecond=0)

st.title("Smart Lab Queue — Умный распределитель очереди на сдачу лаб")
st.caption(
    "Прототип системы прогнозирования времени защиты лабораторных работ на базе Gradient Boosting"
)

st.sidebar.header("Записаться в очередь")
student_name = st.sidebar.text_input("ФИО студента", placeholder="Например, Соколов Артём")
lab_number = st.sidebar.slider("Номер лабораторной работы", 1, 8, 4)
complexity = st.sidebar.slider("Сложность темы (1 - легко, 5 - хардкор)", 1, 5, 3)
attempts = st.sidebar.selectbox("Номер попытки сдачи", [1, 2, 3, 4], index=0)
lines_of_code = st.sidebar.number_input("Объём кода (строк)", 50, 600, 220, step=10)
prof_map = {"Лояльный (1)": 1, "Обычный (2)": 2, "Строгий (3)": 3}
prof_label = st.sidebar.selectbox("Уровень строгости преподавателя", list(prof_map.keys()), index=1)
is_end_sem = st.sidebar.checkbox("Конец семестра / зачётная неделя", value=True)

current_params = {
    "lab_number": lab_number,
    "complexity": complexity,
    "attempts": attempts,
    "lines_of_code": lines_of_code,
    "professor_strictness": prof_map[prof_label],
    "is_end_of_semester": int(is_end_sem),
}

est_time = predict_duration(model, current_params)
st.sidebar.info(f"Прогноз ML-модели: защита займёт **{est_time} мин.**")

if st.sidebar.button("Встать в очередь", type="primary", use_container_width=True):
    name = student_name.strip() if student_name.strip() else f"Студент #{len(st.session_state.queue) + 1}"
    st.session_state.queue.append(
        {
            "student": name,
            **current_params,
            "predicted_min": est_time,
        }
    )
    st.sidebar.success(f"{name} добавлен(а) в очередь.")

tab_queue, tab_analytics = st.tabs(["Живая очередь", "Аналитика и ML-модель"])

with tab_queue:
    col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([2, 2, 3])
    with col_ctrl1:
        if st.button("Завершить текущего (Следующий)", use_container_width=True):
            if st.session_state.queue:
                st.session_state.queue.pop(0)
                st.session_state.queue_start_time = datetime.now().replace(second=0, microsecond=0)
                st.rerun()
    with col_ctrl2:
        if st.button("Задержка преподавателя (+5 мин)", use_container_width=True):
            st.session_state.queue_start_time += timedelta(minutes=5)
            st.rerun()
    with col_ctrl3:
        total_wait = sum(item["predicted_min"] for item in st.session_state.queue)
        st.metric("Общее время очереди", f"{round(total_wait, 1)} мин.", f"Человек в очереди: {len(st.session_state.queue)}")

    if not st.session_state.queue:
        st.success("Очередь пуста! Можно спокойно идти пить кофе.")
    else:
        rows = []
        cursor_time = st.session_state.queue_start_time
        for idx, item in enumerate(st.session_state.queue, start=1):
            start_str = cursor_time.strftime("%H:%M")
            end_time = cursor_time + timedelta(minutes=item["predicted_min"])
            end_str = end_time.strftime("%H:%M")
            rows.append(
                {
                    "№": idx,
                    "Студент": item["student"],
                    "Лаба №": item["lab_number"],
                    "Попытка": item["attempts"],
                    "Строк кода": item["lines_of_code"],
                    "Прогноз (мин)": item["predicted_min"],
                    "Расчётный вход": start_str,
                    "Окончание": end_str,
                }
            )
            cursor_time = end_time

        queue_df = pd.DataFrame(rows)
        st.dataframe(queue_df, use_container_width=True, hide_index=True)

with tab_analytics:
    st.subheader("Метрики качества модели (GradientBoostingRegressor)")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("MAE (ср. ошибка)", f"{metrics['mae']} мин.")
    m2.metric("RMSE", f"{metrics['rmse']} мин.")
    m3.metric("R² (точность)", f"{metrics['r2']}")
    m4.metric("Размер датасета", f"{len(raw_df)} записей")

    c1, c2 = st.columns(2)
    with c1:
        fig_imp = px.bar(
            feature_importance,
            x="importance",
            y="feature",
            orientation="h",
            title="Влияние признаков на длительность защиты",
            labels={"importance": "Важность признака", "feature": "Признак"},
        )
        st.plotly_chart(fig_imp, use_container_width=True)

    with c2:
        fig_scatter = px.scatter(
            eval_df,
            x="actual",
            y="predicted",
            opacity=0.6,
            title="Фактическое время vs Прогноз модели (Test Set)",
            labels={"actual": "Факт (мин)", "predicted": "Прогноз (мин)"},
        )
        fig_scatter.add_shape(
            type="line",
            x0=eval_df["actual"].min(),
            y0=eval_df["actual"].min(),
            x1=eval_df["actual"].max(),
            y1=eval_df["actual"].max(),
            line=dict(color="red", dash="dash"),
        )
        st.plotly_chart(fig_scatter, use_container_width=True)
