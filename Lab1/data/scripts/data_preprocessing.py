
"""Tiền xử lý nội dung email trước khi vector hóa."""

import re

# Nhận diện các thẻ HTML
_HTML = re.compile(r"<[^>]+>")

# Loại ký tự không cần thiết, giữ lại chữ, số, $, !
_NON_ALNUM = re.compile(r"[^a-z0-9\s$!]")


def clean_text(text: str) -> str:
    """
    Chuẩn hóa nội dung email.

    Input:
        text: Nội dung email.

    Output:
        Chuỗi văn bản đã được làm sạch.
    """
    # 1. Chuyển thành chuỗi và chữ thường
    text = str(text).lower()

    # 2. Loại bỏ thẻ HTML
    text = _HTML.sub(" ", text)

    # 3. Loại bỏ ký tự không cần thiết
    text = _NON_ALNUM.sub(" ", text)

    # 4. Gộp khoảng trắng và xóa khoảng trắng thừa
    return re.sub(r"\s+", " ", text).strip()
