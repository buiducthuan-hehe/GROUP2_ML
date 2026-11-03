
"""Trích xuất đặc trưng văn bản bằng TF-IDF."""

from sklearn.feature_extraction.text import TfidfVectorizer

from Lab1.data.scripts.data_preprocessing import clean_text


def make_vectorizer(**kwargs) -> TfidfVectorizer:
    """
    Tạo TF-IDF Vectorizer.

    TF-IDF phải được fit trên tập Train.
    Khi dùng Cross-Validation, đặt vectorizer
    bên trong Pipeline để tránh Data Leakage.
    """
    params = dict(
        preprocessor=clean_text,
        stop_words="english",
        ngram_range=(1, 1),
    )

    # Cho phép thay đổi tham số khi tối ưu mô hình
    params.update(kwargs)

    return TfidfVectorizer(**params)
