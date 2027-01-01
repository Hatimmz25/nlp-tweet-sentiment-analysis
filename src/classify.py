"""Train a binary tweet classifier and export predictions."""
import argparse
import csv
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline


def read_rows(path, width):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    if not rows or any(len(row) != width or not row[-1].strip() for row in rows):
        raise ValueError(f"{path}: expected {width} columns and nonempty text")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("examples/train.csv"))
    parser.add_argument("--test", type=Path, default=Path("examples/test.csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs/predictions.csv"))
    args = parser.parse_args()
    if args.output.resolve() in {args.train.resolve(), args.test.resolve()}:
        parser.error("Choose an output separate from both inputs.")
    _, labels, texts = zip(*read_rows(args.train, 3))
    ids, queries = zip(*read_rows(args.test, 2))
    if set(labels) != {"0", "1"}:
        parser.error("Training labels must contain both 0 and 1 only.")
    model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression())
    model.fit(texts, labels)
    scores = model.predict_proba(queries)[:, 1]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["tweet_id", "sentiment", "positive_probability"])
        for key, score in zip(ids, scores):
            writer.writerow([key, int(score > 0.5), round(score, 6)])
    print(f"Wrote {len(ids)} predictions to {args.output}")


if __name__ == "__main__":
    main()
