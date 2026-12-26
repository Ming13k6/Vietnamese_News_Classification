"""Huấn luyện, đánh giá và lưu ba mô hình phân loại tin tức.

Chạy từ thư mục gốc dự án:
    python -m src.train
"""

from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from src.feature_extraction import load_and_vectorize


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"


def main() -> None:
    """Huấn luyện ba mô hình cùng trên một tập đặc trưng TF-IDF."""
    X_train_tfidf, X_test_tfidf, y_train, y_test, vectorizer = load_and_vectorize()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Cả ba mô hình dùng chung TF-IDF để so sánh công bằng.
    models = {
        "Naive Bayes": (MultinomialNB(), "naive_bayes.pkl"),
        "SVM": (LinearSVC(), "svm.pkl"),
        "Logistic Regression": (
            LogisticRegression(max_iter=1000),
            "logistic_regression.pkl",
        ),
    }

    for name, (model, filename) in models.items():
        print("\n================================")
        print("Training:", name)
        print("================================")

        model.fit(X_train_tfidf, y_train)
        predictions = model.predict(X_test_tfidf)

        print("Accuracy:", accuracy_score(y_test, predictions))
        print("\nClassification Report:")
        print(classification_report(y_test, predictions, zero_division=0))

        model_path = MODELS_DIR / filename
        joblib.dump(model, model_path)
        print("Model saved:", model_path)

    # Vectorizer phải đi kèm model để biến tin tức mới thành đúng đặc trưng đầu vào.
    vectorizer_path = MODELS_DIR / "tfidf_vectorizer.pkl"
    joblib.dump(vectorizer, vectorizer_path)
    print("\nAll models trained and saved successfully!")


if __name__ == "__main__":
    main()
