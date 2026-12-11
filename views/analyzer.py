"""Live Sentiment Analyzer page."""

from __future__ import annotations

import re

import streamlit as st

from database import database
from model import predictor

MAX_CHARS = 5000

SENTIMENT_LABELS = {
    "positive": "Positive",
    "negative": "Negative",
    "neutral": "Neutral",
}

POSITIVE_HINTS = {
    "amazing", "awesome", "best", "brilliant", "delicious", "excellent",
    "fantastic", "good", "great", "happy", "helpful", "impressed", "love",
    "loved", "lovely", "nice", "perfect", "pleased", "recommend", "satisfied",
    "superb", "wonderful", "worth", "friendly", "comfortable",
}
NEGATIVE_HINTS = {
    "angry", "annoying", "awful", "bad", "boring", "broken", "cheap",
    "confusing", "dirty", "disappointed", "disappointing", "expensive", "fail",
    "failed", "hate", "hated", "horrible", "poor", "refund", "rude", "slow",
    "terrible", "useless", "waste", "worst", "worse", "wasteful",
}
NEGATIONS = {
    "not", "never", "no", "none", "cannot", "can't", "don't", "doesn't",
    "didn't", "isn't", "wasn't", "aren't", "weren't", "won't", "wouldn't",
    "couldn't", "shouldn't", "hardly", "barely",
}


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z']+", text.lower())


def _detect_signals(text: str) -> tuple[list[str], list[str]]:
    """Find positive and negative words, flipping words after a negation."""
    tokens = _tokenize(text)
    positive: list[str] = []
    negative: list[str] = []

    for index, token in enumerate(tokens):
        window = tokens[max(0, index - 2): index]
        negated = any(word in NEGATIONS for word in window) or token.endswith("n't")

        if token in POSITIVE_HINTS:
            (negative if negated else positive).append(token)
        elif token in NEGATIVE_HINTS:
            (positive if negated else negative).append(token)

    return positive, negative


def _rule_based_interpretation(text: str, sentiment: str) -> str:
    positive, negative = _detect_signals(text)

    if sentiment == "positive":
        base = "The text reads as a positive opinion or a statement of satisfaction."
        if positive:
            base = (
                "The text shows a clear positive opinion, mainly through words "
                f"such as {', '.join(sorted(set(positive))[:3])}."
            )
        if negative and len(negative) >= len(positive):
            base += (
                f" The rule-based check also found negative wording "
                f"({', '.join(sorted(set(negative))[:2])}), so the text is mixed."
            )
        return base

    if sentiment == "negative":
        base = "The text reads as a negative opinion or a complaint."
        if negative:
            base = (
                "The text shows a clear negative opinion, mainly through words "
                f"such as {', '.join(sorted(set(negative))[:3])}."
            )
        if positive and len(positive) >= len(negative):
            base += (
                f" The rule-based check also found positive wording "
                f"({', '.join(sorted(set(positive))[:2])}), so the text is mixed."
            )
        return base

    base = (
        "The text reads as factual, descriptive or balanced. "
        "It has no strong positive or negative wording."
    )
    if positive or negative:
        found = sorted(set(positive + negative))[:3]
        base += (
            f" The rule-based check did find some opinion words "
            f"({', '.join(found)}), so the label is borderline."
        )
    return base


def _render_result(result: dict, text: str, interpretation: str) -> None:
    sentiment = result["sentiment"]
    label = SENTIMENT_LABELS[sentiment]
    confidence = result["probability"] * 100
    word_count = len(text.split())

    st.markdown(
        f"""
        <div class="sc-result sc-{sentiment}">
            <div class="sc-result-label">{label} sentiment</div>
            <div class="sc-result-meta">Model probability {confidence:.1f}% &nbsp;·&nbsp; {word_count} words</div>
            <div class="sc-result-text">{text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns([3, 2])
    with left:
        st.markdown("**Interpretation** &nbsp;<span class='sc-tag'>rule-based, not the model</span>",
                    unsafe_allow_html=True)
        st.write(interpretation)
    with right:
        st.markdown("**Class probabilities**")
        for name in ("positive", "neutral", "negative"):
            score = result["probabilities"].get(name, 0.0)
            st.progress(score, text=f"{SENTIMENT_LABELS[name]}: {score * 100:.1f}%")


def render() -> None:
    st.title("Live Sentiment Analyzer")
    st.caption(
        "Enter a review, feedback or any text. The trained model classifies it "
        "as Positive, Negative or Neutral."
    )

    text = st.text_area(
        "Text to analyse",
        key="input_text",
        height=170,
        max_chars=MAX_CHARS,
        placeholder=(
            "Example: The product quality is excellent and delivery was fast. "
            "I am very happy with my purchase."
        ),
    )

    words = len(text.split()) if text.strip() else 0
    st.caption(f"{words} words · {len(text)} / {MAX_CHARS} characters")

    analyze_col, clear_col, _ = st.columns([1, 1, 3])
    analyze_clicked = analyze_col.button("Analyze", type="primary", width="stretch")
    clear_clicked = clear_col.button("Clear", width="stretch")

    if clear_clicked:
        st.session_state["input_text"] = ""
        st.session_state.pop("last_result", None)
        st.rerun()

    if analyze_clicked:
        cleaned = " ".join(text.split())
        problem = None

        if not cleaned:
            problem = "Please enter some text before analysing."
        elif not re.search(r"[a-zA-Z]", cleaned):
            problem = "The text has no letters. Please enter normal words."
        elif len(cleaned) > MAX_CHARS:
            problem = f"The text is too long. The limit is {MAX_CHARS} characters."

        if problem:
            st.session_state.pop("last_result", None)
            st.warning(problem)
        else:
            try:
                result = predictor.predict(cleaned)
            except predictor.ModelNotFoundError as error:
                st.error(str(error))
                return

            database.add_analysis(
                cleaned, result["sentiment"], result["probability"]
            )
            st.session_state["last_result"] = {
                "result": result,
                "text": cleaned,
                "interpretation": _rule_based_interpretation(cleaned, result["sentiment"]),
            }

    saved = st.session_state.get("last_result")
    if saved:
        st.divider()
        _render_result(saved["result"], saved["text"], saved["interpretation"])
        if saved["result"]["probability"] < 0.55:
            st.info(
                "The model is not sure about this text. Short or unusual wording "
                "gives a lower probability. Read the label as a hint, not a fact."
            )
        st.caption("This analysis is saved in History and counted in the Dashboard.")
