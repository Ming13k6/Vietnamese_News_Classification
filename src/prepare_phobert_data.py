"""Chuẩn bị và lưu các tập dữ liệu đã tách từ."""
import json
import pandas as pd
from sklearn.model_selection import train_test_split
from src.phobert_common import ROOT, DATA, MODEL, normalize_text, segment_vietnamese


def main():
    df = pd.read_csv(ROOT / "dataset" / "phobert_raw.csv")
    df.columns = df.columns.str.strip().str.lower()
    if not {"title", "content", "label"}.issubset(df.columns):
        raise ValueError("CSV cần title, content, label")
    df = df.dropna(subset=["label"]).copy()
    for col in ["title", "content", "label"]:
        df[col] = df[col].fillna("").map(normalize_text)
    df = df[(df.label != "") & ((df.title != "") | (df.content != ""))]
    df = df.drop_duplicates(subset=["title", "content"]).reset_index(drop=True)
    labels = sorted(df.label.unique().tolist())
    df["label_id"] = df.label.map({name: i for i, name in enumerate(labels)})
    train, rest = train_test_split(df, test_size=0.30, random_state=42, stratify=df.label)
    val, test = train_test_split(rest, test_size=0.5, random_state=42, stratify=rest.label)
    DATA.mkdir(parents=True, exist_ok=True)
    MODEL.mkdir(parents=True, exist_ok=True)
    # Chỉ chạy RDR khi tạo lại dữ liệu. Training đọc trực tiếp các tập đã lưu.
    for name, part in [("train", train), ("validation", val), ("test", test)]:
        part = part.copy()
        part["title_segmented"] = part.title.map(segment_vietnamese)
        part["content_segmented"] = part.content.map(segment_vietnamese)
        part.to_csv(DATA / f"{name}.csv", index=False, encoding="utf-8-sig")
        print(name, len(part))
    (MODEL / "labels.json").write_text(json.dumps(labels, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

