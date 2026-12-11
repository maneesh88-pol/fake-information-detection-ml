import csv, pathlib
from fake_news_detector import train_and_evaluate

DATA = pathlib.Path(__file__).resolve().parents[1] / "data" / "sample_news.csv"

def main():
    texts, labels = [], []
    with DATA.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            texts.append(row["text"]); labels.append(int(row["label"]))
    for r in train_and_evaluate(texts, labels):
        print(f"\n{r.model}: accuracy={r.accuracy:.3f}\n{r.report}")

if __name__ == "__main__":
    main()
