"""Dự đoán chuyên mục bài báo bằng PhoBERT."""
import argparse
import json
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from src.phobert_common import MODEL, MAX_LENGTH, segment_vietnamese


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", required=True)
    parser.add_argument("--title", default="")
    args = parser.parse_args()
    labels = json.loads((MODEL / "labels.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(MODEL / "best", use_fast=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForSequenceClassification.from_pretrained(MODEL / "best").to(device).eval()
    batch = tokenizer(segment_vietnamese(args.title), text_pair=segment_vietnamese(args.text),
                      max_length=MAX_LENGTH, truncation="longest_first", return_tensors="pt")
    with torch.inference_mode():
        scores = model(**{k: v.to(device) for k, v in batch.items()}).logits.softmax(-1)[0]
    index = scores.argmax().item()
    print(json.dumps({"category": labels[index], "confidence": scores[index].item()}, ensure_ascii=False))


if __name__ == "__main__":
    main()

