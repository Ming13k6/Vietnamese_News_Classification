"""Tiền xử lý dữ liệu tin tức tiếng Việt.

Chạy từ thư mục gốc dự án:
    python -m src.preprocessing
"""

from pathlib import Path
import re

import pandas as pd
from underthesea import word_tokenize


# Thư mục gốc của dự án, giúp lệnh chạy không phụ thuộc thư mục hiện tại.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "dataset" / "raw_news.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "dataset" / "processed_news.csv"
REQUIRED_COLUMNS = {"Title", "Content", "Category"}


def clean_text(text: object) -> str:
    """Làm sạch HTML, URL, ký tự thừa và chuẩn hóa khoảng trắng."""
    text = str(text).lower()
    text = re.sub(r"<[^>]+>", " ", text)  # Xóa các thẻ HTML.
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)  # Xóa URL.
    text = re.sub(r"[^a-zA-Z0-9À-ỹ\s.,!?]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize_vietnamese(text: str) -> str:
    """Tách từ tiếng Việt, ví dụ: 'bách khoa' -> 'bách_khoa'."""
    return word_tokenize(text, format="text")


def main() -> None:
    """Đọc dữ liệu thô, xử lý văn bản và lưu dữ liệu đầu ra."""
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Không tìm thấy {RAW_DATA_PATH}. Hãy thêm file raw_news.csv vào dataset/."
        )

    df = pd.read_csv(RAW_DATA_PATH)
    missing_columns = REQUIRED_COLUMNS - set(df.columns)
    if missing_columns:
        raise ValueError(
            "Dataset thiếu cột bắt buộc: " + ", ".join(sorted(missing_columns))
        )

    print("Số lượng bài báo:", len(df))
    print(df.head())

    # Điền giá trị rỗng rồi kết hợp tiêu đề với nội dung bài báo.
    df["Title"] = df["Title"].fillna("")
    df["Content"] = df["Content"].fillna("")
    df["content"] = df["Title"] + " " + df["Content"]

    # Làm sạch trước, sau đó dùng Underthesea để tách từ tiếng Việt.
    df["content"] = df["content"].apply(clean_text)
    df["content"] = df["content"].apply(tokenize_vietnamese)

    # Chỉ giữ đầu vào và nhãn; loại các dòng không đủ dữ liệu.
    processed_df = df[["content", "Category"]].rename(columns={"Category": "category"})
    processed_df = processed_df.dropna()

    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    processed_df.to_csv(PROCESSED_DATA_PATH, index=False, encoding="utf-8-sig")

    print("\nPreprocessing completed!")
    print("Số bài báo sau xử lý:", len(processed_df))
    print(processed_df.head())


if __name__ == "__main__":
    main()
