"""Build the SentiScope training dataset.

Sources
-------
1. UCI "Sentiment Labelled Sentences" (binary: positive / negative).
   https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences
   Licence: CC BY 4.0. Contains 1000 sentences each from Amazon, IMDB and Yelp.

2. Neutral sentences: `neutral_sentences.txt` and
   `neutral_review_sentences.txt` in this folder. These are hand-written
   factual statements with no positive or negative opinion, about 480 of them.
   The second file uses the same product, delivery, food and movie words as the
   UCI reviews, so the model does not learn to treat common nouns as neutral.
   The original UCI dataset has no neutral class, so this supplementary set
   makes the three-class task possible. These sentences are not independently
   verified ground truth, only a documented, hand-curated set.

Run:  python data/build_dataset.py
"""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent
UCI_URL = (
    "https://archive.ics.uci.edu/static/public/331/"
    "sentiment+labelled+sentences.zip"
)
UCI_FILES = {
    "amazon_cells_labelled.txt": "amazon",
    "imdb_labelled.txt": "imdb",
    "yelp_labelled.txt": "yelp",
}
LABELS = {1: "positive", 0: "negative"}


def load_uci() -> pd.DataFrame:
    """Download the UCI archive in memory and return a text/label table."""
    print(f"Downloading {UCI_URL}")
    with urllib.request.urlopen(UCI_URL, timeout=60) as response:
        raw = response.read()

    rows = []
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        names = {Path(n).name: n for n in archive.namelist()}
        for filename, source in UCI_FILES.items():
            text = archive.read(names[filename]).decode("utf-8", errors="ignore")
            for line in text.splitlines():
                if "\t" not in line:
                    continue
                sentence, label = line.rsplit("\t", 1)
                sentence, label = sentence.strip(), label.strip()
                if not sentence or label not in {"0", "1"}:
                    continue
                rows.append(
                    {"text": sentence, "label": LABELS[int(label)], "source": source}
                )
    return pd.DataFrame(rows)


def load_neutral() -> pd.DataFrame:
    """Read the hand-curated neutral sentences from both files."""
    frames = []
    for name in ("neutral_sentences.txt", "neutral_review_sentences.txt"):
        path = DATA_DIR / name
        sentences = [
            line.strip() for line in path.read_text(encoding="utf-8").splitlines()
        ]
        sentences = [s for s in sentences if s]
        frames.append(
            pd.DataFrame({"text": sentences, "label": "neutral", "source": "curated"})
        )
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    frame = pd.concat([load_uci(), load_neutral()], ignore_index=True)

    frame["text"] = frame["text"].str.replace(r"\s+", " ", regex=True).str.strip()
    frame = frame[frame["text"].str.len() >= 3]
    frame = frame.drop_duplicates(subset=["text"]).reset_index(drop=True)
    frame = frame.sample(frac=1.0, random_state=42).reset_index(drop=True)

    out = DATA_DIR / "dataset.csv"
    frame.to_csv(out, index=False, encoding="utf-8")
    print(f"Saved {len(frame)} rows to {out}")
    print(frame["label"].value_counts())


if __name__ == "__main__":
    main()
