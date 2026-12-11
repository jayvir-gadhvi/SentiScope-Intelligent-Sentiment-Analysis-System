"""Dashboard page: real statistics from saved analyses."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from database import database

COLORS = {
    "positive": "#2F7D5A",
    "negative": "#B4453C",
    "neutral": "#64748B",
}
LABELS = {"positive": "Positive", "negative": "Negative", "neutral": "Neutral"}


def _distribution_chart(stats: dict) -> go.Figure:
    counts = stats["counts"]
    names = [
        f"{LABELS[name]} · {stats['percentages'][name]:.0f}%"
        for name in ("positive", "negative", "neutral")
    ]
    values = [counts[name] for name in ("positive", "negative", "neutral")]

    figure = go.Figure(
        data=[
            go.Pie(
                labels=names,
                values=values,
                hole=0.55,
                marker={"colors": [COLORS["positive"], COLORS["negative"], COLORS["neutral"]]},
                textinfo="none",
                hovertemplate="%{label}<br>%{value} analyses<extra></extra>",
                sort=False,
            )
        ]
    )
    figure.update_layout(
        margin={"l": 8, "r": 8, "t": 8, "b": 8},
        height=260,
        showlegend=True,
        legend={"orientation": "h", "y": -0.1, "x": 0.5, "xanchor": "center"},
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, system-ui, sans-serif", "size": 12, "color": "#1F2328"},
    )
    return figure


def _count_chart(stats: dict) -> go.Figure:
    counts = stats["counts"]
    names = ["Positive", "Negative", "Neutral"]
    values = [counts["positive"], counts["negative"], counts["neutral"]]

    figure = go.Figure(
        data=[
            go.Bar(
                x=names,
                y=values,
                marker_color=[COLORS["positive"], COLORS["negative"], COLORS["neutral"]],
                width=[0.55, 0.55, 0.55],
                hovertemplate="%{x}: %{y}<extra></extra>",
            )
        ]
    )
    figure.update_layout(
        margin={"l": 8, "r": 8, "t": 8, "b": 8},
        height=260,
        bargap=0.9,
        yaxis={"title": None, "gridcolor": "#EAE7E1", "zeroline": False},
        xaxis={"title": None},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, system-ui, sans-serif", "size": 12, "color": "#1F2328"},
    )
    return figure


def render() -> None:
    stats = database.get_stats()

    st.title("Dashboard")
    st.caption("Real counts from the analyses saved in the local database.")

    if stats["total"] == 0:
        st.markdown(
            """
            <div class="sc-empty">
                <div class="sc-empty-title">No analyses yet</div>
                <p>Open <b>Live Analyzer</b> and analyse some text. The numbers,
                charts and recent list on this page fill in after the first analysis.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    columns = st.columns(4)
    values = [
        ("Total analyses", str(stats["total"])),
        (
            f"Positive · {stats['percentages']['positive']:.0f}%",
            str(stats["counts"]["positive"]),
        ),
        (
            f"Negative · {stats['percentages']['negative']:.0f}%",
            str(stats["counts"]["negative"]),
        ),
        (
            f"Neutral · {stats['percentages']['neutral']:.0f}%",
            str(stats["counts"]["neutral"]),
        ),
    ]
    for column, (title, value) in zip(columns, values):
        column.metric(title, value)

    dominant = stats["dominant"]
    if dominant:
        st.caption(
            f"Dominant sentiment: **{LABELS[dominant]}** "
            f"({stats['counts'][dominant]} of {stats['total']} analyses)."
        )

    left, right = st.columns(2)
    with left:
        st.subheader("Distribution")
        st.plotly_chart(_distribution_chart(stats), width="stretch", config={"displayModeBar": False})
    with right:
        st.subheader("Counts")
        st.plotly_chart(_count_chart(stats), width="stretch", config={"displayModeBar": False})

    st.subheader("Recent analyses")
    recent = database.get_analyses(limit=5)
    recent = recent.copy()
    recent["Sentiment"] = recent["sentiment"].str.title()
    recent["Probability"] = (recent["confidence"] * 100).round(1).astype(str) + "%"
    recent["Text"] = recent["text"].str.slice(0, 90)
    recent["When"] = recent["created_at"]
    st.dataframe(
        recent[["Sentiment", "Probability", "Text", "When"]],
        width="stretch",
        hide_index=True,
    )
