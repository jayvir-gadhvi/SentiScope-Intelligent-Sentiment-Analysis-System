"""Analysis History page: view, delete and export saved analyses."""

from __future__ import annotations

import streamlit as st

from database import database


def _as_table(frame):
    table = frame.copy()
    table["Sentiment"] = table["sentiment"].str.title()
    table["Probability"] = (table["confidence"] * 100).round(1).astype(str) + "%"
    table["Text"] = table["text"].str.slice(0, 80)
    table["When"] = table["created_at"]
    table["ID"] = table["id"]
    return table[["ID", "Sentiment", "Probability", "Text", "When"]]


def render() -> None:
    st.title("Analysis History")
    st.caption("Every successful analysis is stored locally in SQLite.")

    frame = database.get_analyses()

    if frame.empty:
        st.markdown(
            """
            <div class="sc-empty">
                <div class="sc-empty-title">History is empty</div>
                <p>Analyse some text first. The saved records will appear here.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    st.dataframe(_as_table(frame), width="stretch", hide_index=True)

    csv = frame[["id", "text", "sentiment", "confidence", "created_at"]].to_csv(
        index=False
    )
    st.download_button(
        "Export as CSV",
        data=csv,
        file_name="sentiscope_history.csv",
        mime="text/csv",
    )

    st.divider()
    st.subheader("Record details")
    ids = frame["id"].tolist()
    selected = st.selectbox(
        "Select a record",
        options=ids,
        format_func=lambda value: f"#{value} · "
        + str(frame.loc[frame['id'] == value, 'sentiment'].iloc[0]).title(),
    )

    record = database.get_analysis(int(selected))
    if record:
        st.markdown(f"**Text**")
        st.write(record["text"])
        col_a, col_b, col_c = st.columns(3)
        col_a.markdown(f"**Sentiment**\n\n{record['sentiment'].title()}")
        col_b.markdown(f"**Probability**\n\n{record['confidence'] * 100:.1f}%")
        col_c.markdown(f"**When**\n\n{record['created_at']}")

        if st.button("Delete this record"):
            database.delete_analysis(int(selected))
            st.success(f"Record #{selected} deleted.")
            st.rerun()

    st.divider()
    st.subheader("Clear history")
    confirm = st.checkbox("I understand this removes every saved analysis.")
    if st.button("Clear all history", disabled=not confirm):
        removed = database.clear_analyses()
        st.success(f"Removed {removed} records.")
        st.rerun()
