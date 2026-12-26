"""Chia tập dữ liệu và chuyển văn bản sang vector TF-IDF.

Chạy từ thư mục gốc dự án:
    python -m src.feature_extraction
"""

from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DATA_PATH = PROJECT_ROOT / "dataset" / "processed_news.csv"


def load_and_vectorize():
    """Đọc dữ liệu, chia train/test và tạo chung một bộ TF-IDF."""
    if not PROCESSED_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Không tìm thấy {PROCESSED_DATA_PATH}. Hãy chạy python -m src.preprocessing trước."
        )

    df = pd.read_csv(PROCESSED_DATA_PATH)
    required_columns = {"content", "category"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(
            "Dữ liệu đã xử lý thiếu cột: " + ", ".join(sorted(missing_columns))
        )

    # X là văn bản đầu vào; y là nhãn chuyên mục.
    X = df["content"].fillna("")
    y = df["category"]

    # stratify giữ tỷ lệ các nhãn giữa hai tập để đánh giá công bằng.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.3,
        random_state=42,
        stratify=y,
    )

    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))

    # Dùng unigram và bigram, tối đa 20.000 đặc trưng.
    vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1, 2))

    # Chỉ fit trên train để không làm lộ thông tin của tập test (data leakage).
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    return X_train_tfidf, X_test_tfidf, y_train, y_test, vectorizer


def main() -> None:
    """Thực thi bước TF-IDF và hiển thị kích thước ma trận đầu ra."""
    X_train_tfidf, X_test_tfidf, _, _, _ = load_and_vectorize()
    print("\nTF-IDF completed!")
    print("Training matrix:", X_train_tfidf.shape)
    print("Testing matrix:", X_test_tfidf.shape)


if __name__ == "__main__":
    main()
