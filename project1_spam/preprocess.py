"""Làm sạch văn bản và dựng TF-IDF."""
import re

from sklearn.feature_extraction.text import TfidfVectorizer

_HTML = re.compile(r"<[^>]+>")
_NON_ALNUM = re.compile(r"[^a-z0-9\s$!]")  # giữ lại $ và ! vì hay gặp ở spam


def clean_text(text: str) -> str:
    """Chữ thường, bỏ thẻ HTML và ký tự thừa."""
    text = _HTML.sub(" ", str(text).lower())
    text = _NON_ALNUM.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def make_vectorizer(**kwargs) -> TfidfVectorizer:
    """TF-IDF (bỏ stop words). LUÔN đặt trong Pipeline để chỉ fit trên train."""
    params = dict(preprocessor=clean_text, stop_words="english", ngram_range=(1, 1))
    params.update(kwargs)
    return TfidfVectorizer(**params)
