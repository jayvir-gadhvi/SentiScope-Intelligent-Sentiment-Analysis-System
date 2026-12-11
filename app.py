"""SentiScope - intelligent sentiment analysis system.

Run:  streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from database import database
from views import analyzer, dashboard, history

BASE_DIR = Path(__file__).resolve().parent
CSS_PATH = BASE_DIR / "assets" / "style.css"

PAGES = {
    "Live Analyzer": analyzer.render,
    "Dashboard": dashboard.render,
    "History": history.render,
}


def load_css() -> None:
    if CSS_PATH.exists():
        st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(
        page_title="SentiScope",
        page_icon="◆",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    load_css()
    database.init_db()

    with st.sidebar:
        st.markdown(
            """
            <div class="sc-brand">
                <div class="sc-brand-mark">◆</div>
                <div>
                    <div class="sc-brand-name">SentiScope</div>
                    <div class="sc-brand-sub">Sentiment analysis</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        page = st.radio("Navigation", list(PAGES), label_visibility="collapsed")
        st.markdown(
            """
            <div class="sc-sidebar-note">
                TF-IDF + Logistic Regression<br>
                Positive · Negative · Neutral
            </div>
            """,
            unsafe_allow_html=True,
        )

    PAGES[page]()


if __name__ == "__main__":
    main()
