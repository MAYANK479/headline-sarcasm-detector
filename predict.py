import argparse
import re
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import LinearSVC


DATASET_PATH = Path("archive/Sarcasm_Headlines_Dataset.json")
MODEL_PATH = Path("models/sarcasm_detector.joblib")


def normalize_text(text):
    text = str(text).lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_source(value):
    match = re.search(r"([a-z0-9.-]+\.[a-z]{2,})", str(value).lower())
    return match.group(1).replace("www.", "") if match else "unknown"


def load_training_data():
    df = pd.read_json(DATASET_PATH, lines=True)
    df = df.rename(columns={"headline": "text", "is_sarcastic": "label"})
    df = df[["article_link", "text", "label"]].dropna().copy()
    df["text"] = df["text"].apply(normalize_text)
    df["source"] = df["article_link"].apply(extract_source)
    return df[["text", "source"]], df["label"]


def build_model():
    preprocessor = ColumnTransformer(
        [
            (
                "text",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.95,
                    sublinear_tf=True,
                    stop_words="english",
                ),
                "text",
            ),
            (
                "source",
                OneHotEncoder(handle_unknown="ignore"),
                ["source"],
            ),
        ]
    )

    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("classifier", LinearSVC(C=1.0)),
        ]
    )


def load_or_train_model(force_retrain=False):
    if MODEL_PATH.exists() and not force_retrain:
        return joblib.load(MODEL_PATH)

    X_train, y_train = load_training_data()
    model = build_model()
    model.fit(X_train, y_train)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    return model


def parse_args():
    parser = argparse.ArgumentParser(
        description="Predict whether a news headline is sarcastic."
    )
    parser.add_argument(
        "--headline",
        required=True,
        help='Headline text to classify, for example: "local man wins argument with cat"',
    )
    parser.add_argument(
        "--source",
        default="unknown",
        help="Source domain such as theonion.com or huffingtonpost.com",
    )
    parser.add_argument(
        "--article-link",
        default=None,
        help="Optional full article URL. If provided, the script extracts the source from it.",
    )
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Retrain the model from the dataset and overwrite the saved joblib file.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    model = load_or_train_model(force_retrain=args.retrain)

    source_value = extract_source(args.article_link) if args.article_link else extract_source(args.source)
    text_value = normalize_text(args.headline)

    sample = pd.DataFrame(
        [{"text": text_value, "source": source_value}]
    )

    prediction = int(model.predict(sample)[0])
    decision_score = float(model.decision_function(sample)[0])

    label_name = "Sarcastic" if prediction == 1 else "Not Sarcastic"

    print(f"Headline: {args.headline}")
    print(f"Source: {source_value}")
    print(f"Prediction: {label_name}")
    print(f"Label: {prediction}")
    print(f"Decision score: {decision_score:.4f}")
    print(f"Model file: {MODEL_PATH}")


if __name__ == "__main__":
    main()
