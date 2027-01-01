"""Đánh giá checkpoint đã chọn bằng validation."""
import json
import pandas as pd
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers.utils import logging as transformers_logging
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, ConfusionMatrixDisplay
from src.phobert_common import DATA, MODEL, RESULTS
from src.phobert_data import NewsDataset, make_collator


def main():
    transformers_logging.set_verbosity_error()
    labels = json.loads((MODEL / "labels.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(MODEL / "best", use_fast=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForSequenceClassification.from_pretrained(MODEL / "best").to(device).eval()
    RESULTS.mkdir(parents=True, exist_ok=True)
    for split in ["train", "test"]:
        df = pd.read_csv(DATA / f"{split}.csv").fillna("")
        loader = DataLoader(NewsDataset(df), batch_size=8, collate_fn=make_collator(tokenizer))
        pred = []
        with torch.inference_mode():
            for batch in loader:
                batch.pop("labels")
                logits = model(**{k: v.to(device) for k, v in batch.items()}).logits
                pred.extend(logits.argmax(-1).cpu().tolist())
        actual = df.label_id.tolist()
        p, r, f, _ = precision_recall_fscore_support(actual, pred, labels=list(range(len(labels))), average="macro", zero_division=0)
        metrics = dict(accuracy=accuracy_score(actual, pred), precision=p, recall=r, f1=f, macro_f1=f)
        (RESULTS / f"{split}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        if split == "test":
            report = classification_report(actual, pred, labels=list(range(len(labels))), target_names=labels, zero_division=0)
            (RESULTS / "classification_report.txt").write_text(report, encoding="utf-8")
            out = pd.DataFrame({"actual": [labels[i] for i in actual], "predicted": [labels[i] for i in pred],
                                "correct": [a == b for a, b in zip(actual, pred)]})
            if "source_id" in df:
                out.insert(0, "source_id", df.source_id)
            else:
                out.insert(0, "title", df.title)
            out.to_csv(RESULTS / "predictions.csv", index=False, encoding="utf-8-sig")
            fig, ax = plt.subplots(figsize=(8, 6))
            ConfusionMatrixDisplay.from_predictions(actual, pred, labels=list(range(len(labels))), display_labels=labels, ax=ax)
            fig.tight_layout()
            fig.savefig(RESULTS / "confusion_matrix.png")
            plt.close(fig)
        print(split, metrics)


if __name__ == "__main__":
    main()

