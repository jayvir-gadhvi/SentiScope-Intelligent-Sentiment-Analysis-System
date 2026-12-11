# SentiScope — Intelligent Sentiment Analysis System

A compact sentiment analysis mini-project. Paste a sentence, a review or a
paragraph and the trained model classifies it as **Positive**, **Negative** or
**Neutral**. Every analysis is saved in a local SQLite database, so the
dashboard and the history show real data.

Built with Python, scikit-learn and Streamlit.

## Key features

1. **Live Sentiment Analyzer** — the first page. Text input, validation, a
   prediction from the trained model, the model probability, and a short
   rule-based interpretation. The interpretation is labelled as rule-based and
   is separate from the model output.
2. **Dashboard** — total analyses, counts and percentages for each class, a
   sentiment distribution chart, a count chart, and the five most recent
   analyses. All values come from the database.
3. **History** — a table of saved analyses, record details, delete one record,
   clear all history with a confirmation, and CSV export.

## Technology stack

| Part | Tool |
| --- | --- |
| Language | Python 3.11+ |
| Classical ML | scikit-learn (TF-IDF + Logistic Regression) |
| Data handling | pandas, numpy |
| User interface | Streamlit |
| Charts | Plotly |
| Storage | SQLite (standard library `sqlite3`) |
| Model file | joblib (`.pkl`) |

## Machine learning workflow

```
user text
   ↓
basic text cleaning (whitespace only, negations kept)
   ↓
TF-IDF vectorizer (max_features=5000, ngram_range=(1, 2))
   ↓
Logistic Regression classifier (max_iter=1000)
   ↓
label + model probability
```

There is no external API and no deep learning. The labels come only from the
trained pipeline.

### Training data

- **Positive and negative:** UCI *Sentiment Labelled Sentences* dataset
  (`amazon_cells_labelled.txt`, `imdb_labelled.txt`, `yelp_labelled.txt`),
  1000 sentences each, licence CC BY 4.0.
  <https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences>
- **Neutral:** the UCI dataset has no neutral class. Two hand-written files in
  `data/` add 482 neutral sentences with no positive or negative opinion:
  - `neutral_sentences.txt` — factual statements (schedules, addresses,
    specifications).
  - `neutral_review_sentences.txt` — factual statements that use the same
    product, delivery, food and movie words as the review data. This file
    reduces a real problem: without it, common nouns such as "package" became
    neutral markers.

The neutral sentences are a documented, hand-curated set. They are not
independently verified ground truth, and the numbers below show that.

After cleaning and de-duplication: 3464 rows (1490 positive, 1492 negative,
482 neutral). Split: 80% train (2771 rows), 20% test (693 rows), stratified,
`random_state=42`.

The neutral class is smaller, so the classifier uses
`class_weight={"negative": 1.0, "neutral": 1.8, "positive": 1.0}`. Full
`"balanced"` weights pushed neutral too hard and mislabelled clear positive
reviews.

## Model evaluation results

Measured on the 693-row test split by `model/train_model.py`
(`python model/train_model.py` prints the same numbers and writes
`model/metrics.json`).

| Class | Precision | Recall | F1-score | Support |
| --- | --- | --- | --- | --- |
| Negative | 0.800 | 0.829 | 0.814 | 299 |
| Neutral | 0.950 | 0.990 | 0.969 | 96 |
| Positive | 0.827 | 0.785 | 0.806 | 298 |
| **Accuracy** | | | **0.833** | 693 |
| **Macro F1** | | | **0.863** | 693 |

Confusion matrix (rows = actual, columns = predicted):

```
              predicted
actual      negative  neutral  positive
negative         248        2        49
neutral            1       95         0
positive          61        3       234
```

The neutral score is high partly because the neutral test rows come from the
same hand-written files as the neutral training rows. On text from other
domains the neutral score is lower. See Limitations.

## Project structure

```
SentiScope/
├── app.py                      # page config, sidebar navigation, routing
├── model/
│   ├── train_model.py          # trains and evaluates the model
│   ├── predictor.py            # loads the model, returns label + probability
│   ├── sentiment_model.pkl     # fitted pipeline (about 300 KB)
│   └── metrics.json            # measured evaluation results
├── data/
│   ├── dataset.csv             # prepared training data
│   ├── build_dataset.py        # rebuilds dataset.csv from UCI + neutral files
│   ├── neutral_sentences.txt
│   └── neutral_review_sentences.txt
├── database/
│   └── database.py             # SQLite helpers (save, read, delete, stats)
├── views/
│   ├── analyzer.py             # Live Sentiment Analyzer
│   ├── dashboard.py            # Dashboard
│   └── history.py              # History and CSV export
├── assets/
│   └── style.css
├── screenshots/
│   └── analyzer.png
├── .streamlit/
│   └── config.toml
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

## Installation

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Linux or macOS:

```bash
source .venv/bin/activate
```

Then:

```bash
pip install -r requirements.txt
```

## How to train the model

The trained model file is included, so this step is optional:

```bash
python model/train_model.py
```

`data/dataset.csv` is also included. To rebuild it from the original sources
(internet needed):

```bash
python data/build_dataset.py
```

## How to run the application

```bash
streamlit run app.py
```

Open <http://localhost:8501>. The browser opens the **Live Sentiment Analyzer**
first.

The database file `database/sentiscope.db` is created on the first run. It is
not committed to git.

## Public demo (optional)

Streamlit Community Cloud gives a free public link:

1. Push this folder to a public GitHub repository.
2. Go to <https://share.streamlit.io> and sign in with GitHub.
3. Choose the repository, the branch, and `app.py` as the main file.
4. Deploy. The build takes a few minutes.

Note: on a hosted server the SQLite file lives inside the container. History
and dashboard counts reset when the app restarts, and all visitors share the
same rows. For a small demo that is acceptable. For a permanent store, move
the data to a hosted database.

## Screenshots

Live Sentiment Analyzer:

![Live Sentiment Analyzer](screenshots/analyzer.png)

The dashboard and the history are empty until you analyse some text. Add your
own screenshots after a few analyses.

## Dataset references

- Kotzias, D., Denil, M., De Freitas, N., Smyth, P. (2015). *From Group to
  Individual Labels using Deep Features.* KDD 2015. UCI Machine Learning
  Repository, *Sentiment Labelled Sentences Data Set*.
  <https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences>
- Neutral examples: written for this project, in `data/`.

## Limitations

- **Neutral data is hand-written.** 482 sentences are not a large or diverse
  neutral sample. A random test split reuses the style of the training files,
  so the neutral F1 of 0.969 is optimistic. Expect much lower neutral scores on
  new text.
- **Manual check.** On 14 sentences written in a different style (for example
  app problems, laptop reviews), the model got 11 of 14 right. Failures were
  sentences with few known sentiment words, such as "The laptop is fast and the
  screen looks beautiful" (predicted Neutral).
- **Short text is weak.** One or two words give unstable predictions.
- **No sarcasm.** "Great, the screen broke on day two" is read as positive.
- **English only.** Hinglish and other languages are not supported.
- **Probabilities are not calibrated.** The value shown is the model
  probability, not a guaranteed confidence.
- **The interpretation text is rule-based.** It uses a small word list and
  negation handling. It is not the model output and it can disagree with it.

## Future improvements

- Replace the hand-written neutral set with a labelled three-class dataset
  (for example product reviews rated 3 out of 5).
- Calibrate probabilities with `CalibratedClassifierCV`.
- Compare against a linear SVM and a small transformer, and report both.
- Add batch analysis of a CSV file.
- Add pagination to the history table for large databases.

## License

MIT. See `LICENSE`.
