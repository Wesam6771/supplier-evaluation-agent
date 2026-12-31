from __future__ import annotations

import json
import os
import sys

import pandas as pd
import streamlit as st

# ודא ש-tools.py נטען גם אם מפעילים מתיקייה אחרת
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

from agent import DEFAULT_MODELS, run_agent  # noqa: E402
from tools import DEFAULT_WEIGHTS  # noqa: E402

st.set_page_config(page_title="הערכת ספקים — חלק 2", layout="wide")

st.markdown(
    """
    <style>
    .main, .stMarkdown, .stTextInput, .stChatMessage, .stButton button {
        direction: rtl;
        text-align: right;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("סוכן הערכת ספקים ובחירת ספק להזמנה")
st.caption("הערה: בשכבה חינמית האפליקציה עלולה 'להירדם' ולהיטען בפעם הראשונה תוך עשרות שניות.")

with st.sidebar:
    st.header("הגדרות מודל ומשקלים")
    model_choice = st.selectbox("מודל (Google AI Studio)", DEFAULT_MODELS, index=0)

    w_price = st.slider("משקל מחיר", 0.0, 1.0, DEFAULT_WEIGHTS["price"], 0.05)
    w_on_time = st.slider("משקל עמידה בזמנים", 0.0, 1.0, DEFAULT_WEIGHTS["on_time"], 0.05)
    w_quality = st.slider("משקל איכות", 0.0, 1.0, DEFAULT_WEIGHTS["quality"], 0.05)
    w_lead = st.slider("משקל זמן אספקה", 0.0, 1.0, DEFAULT_WEIGHTS["lead_time"], 0.05)

    total_w = w_price + w_on_time + w_quality + w_lead
    if total_w == 0:
        weights = DEFAULT_WEIGHTS.copy()
        st.warning("סכום המשקלים 0 — הוחזרו משקלי ברירת המחדל.")
    else:
        weights = {
            "price": w_price / total_w,
            "on_time": w_on_time / total_w,
            "quality": w_quality / total_w,
            "lead_time": w_lead / total_w,
        }
        if abs(total_w - 1.0) > 1e-6:
            st.info(f"המשקלים נורמלו אוטומטית (סכום מקורי: {total_w:.2f}).")

    if st.button("שיחה חדשה", use_container_width=True):
        st.session_state.messages = []
        st.session_state.last_traces = []
        st.session_state.last_ranking = None
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_traces" not in st.session_state:
    st.session_state.last_traces = []
if "last_ranking" not in st.session_state:
    st.session_state.last_ranking = None

example_questions = [
    "איזה ספק לבחור להזמנה של 500 יחידות מ-P-200 עד 2027-01-20?",
    "השווה בין הספקים הזמינים עבור P-200 בכמות 200 עד 2027-02-01.",
    "מי הספק הכי אמין בזמנים ומה רווח וילסון שלו?",
    "האם הספק הזול ביותר עומד בכל התנאים או שנפסל?",
]

st.markdown("**שאלות לדוגמה:**")
ex_cols = st.columns(len(example_questions))
clicked_question = None
for i, q in enumerate(example_questions):
    if ex_cols[i].button(q, key=f"ex_{i}", use_container_width=True):
        clicked_question = q

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_input = st.chat_input("כתוב שאלה לקניין (למשל פריט, כמות ותאריך יעד)...")
prompt = clicked_question or user_input

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("הסוכן מפעיל כלים ומחשב דירוג..."):
            reply, traces, ranking = run_agent(
                messages=st.session_state.messages,
                model_name=model_choice,
                weights=weights,
            )
        st.markdown(reply)

        if ranking and ranking.get("ranking"):
            rows = []
            for idx, r in enumerate(ranking["ranking"], start=1):
                scores = r.get("scores", {})
                rows.append(
                    {
                        "דירוג": idx,
                        "ספק": f"{r.get('name')} ({r.get('supplier_id')})",
                        "ציון כולל": r.get("total_score"),
                        "מחיר": scores.get("price"),
                        "עמידה בזמנים": scores.get("on_time"),
                        "איכות": scores.get("quality"),
                        "זמן אספקה": scores.get("lead_time"),
                        "אחוז בזמן": r.get("on_time_rate"),
                        "רווח וילסון 95%": str(r.get("on_time_wilson_95")),
                        "PPM פגומים": r.get("defect_ppm"),
                        "אזהרת מיעוט נתונים": "כן" if r.get("low_data_warning") else "לא",
                    }
                )
            st.subheader("טבלת דירוג ספקים")
            st.dataframe(pd.DataFrame(rows), use_container_width=True)

        if ranking and ranking.get("rejected_quotes"):
            rej_rows = [
                {
                    "ספק": f"{q.get('name')} ({q.get('supplier_id')})",
                    "מחיר יחידה": q.get("unit_price"),
                    "MOQ": q.get("moq"),
                    "זמן אספקה (ימים)": q.get("lead_time_days"),
                    "תוקף": q.get("valid_until"),
                    "סיבת פסילה": q.get("rejection_reason"),
                }
                for q in ranking["rejected_quotes"]
            ]
            st.subheader("ספקים שנפסלו")
            st.dataframe(pd.DataFrame(rej_rows), use_container_width=True)

        with st.expander("צעדי הסוכן (כלים, ארגומנטים ופלט)"):
            st.code(json.dumps(traces, ensure_ascii=False, indent=2), language="json")

    st.session_state.messages.append({"role": "assistant", "content": reply})
    st.session_state.last_traces = traces
    st.session_state.last_ranking = ranking
