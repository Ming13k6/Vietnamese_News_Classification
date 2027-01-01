"""Fine-tune PhoBERT với early stopping theo macro F1 validation."""
import argparse
import json
import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from transformers.utils import logging as transformers_logging
from sklearn.metrics import accuracy_score, f1_score
from src.phobert_common import DATA, MODEL, RESULTS, MODEL_NAME
from src.phobert_data import NewsDataset, make_collator


def main():
    transformers_logging.set_verbosity_error()
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="Giới hạn mỗi tập để smoke test")
    parser.add_argument("--smoke", action="store_true", help="Lưu riêng vào thư mục smoke")
    args = parser.parse_args()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    labels = json.loads((MODEL / "labels.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=len(labels),
        id2label=dict(enumerate(labels)), label2id={v: i for i, v in enumerate(labels)}).to(device)
    frames = [pd.read_csv(DATA / f"{name}.csv").fillna("") for name in ("train", "validation")]
    if args.limit:
        frames = [f.sample(n=min(args.limit, len(f)), random_state=42) for f in frames]
    loaders = [DataLoader(NewsDataset(f), batch_size=args.batch_size, shuffle=i == 0,
                          collate_fn=make_collator(tokenizer)) for i, f in enumerate(frames)]
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    steps = len(loaders[0]) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(steps * 0.1), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    destination = MODEL / ("smoke" if args.smoke else "best")
    results = RESULTS / "smoke" if args.smoke else RESULTS
    results.mkdir(parents=True, exist_ok=True)
    best, stale, history = -1.0, 0, []
    for epoch in range(args.epochs):
        losses = []
        predictions, actual = [], []
        for training, loader in [(True, loaders[0]), (False, loaders[1])]:
            model.train(training)
            total, count = 0.0, 0
            for batch in loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                if training:
                    optimizer.zero_grad(set_to_none=True)
                with torch.set_grad_enabled(training):
                    with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
                        output = model(**batch)
                    if not torch.isfinite(output.loss):
                        raise RuntimeError("Loss không hữu hạn")
                    if training:
                        scaler.scale(output.loss).backward()
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        scaler.step(optimizer)
                        scaler.update()
                        scheduler.step()
                    else:
                        predictions.extend(output.logits.argmax(-1).cpu().tolist())
                        actual.extend(batch["labels"].cpu().tolist())
                n = len(batch["labels"])
                total += output.loss.item() * n
                count += n
            losses.append(total / count)
        f1 = f1_score(actual, predictions, average="macro", zero_division=0)
        record = dict(epoch=epoch+1, training_loss=losses[0], validation_loss=losses[1],
                      validation_accuracy=accuracy_score(actual, predictions), validation_macro_f1=f1)
        history.append(record)
        print(record, flush=True)
        pd.DataFrame(history).to_csv(results / "training_history.csv", index=False)
        if f1 > best:
            best, stale = f1, 0
            model.save_pretrained(destination)
            tokenizer.save_pretrained(destination)
        else:
            stale += 1
            if stale >= 2:
                break


if __name__ == "__main__":
    main()

