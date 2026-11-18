
"""
LAB 3 - ROLE A UNIT TESTS

Kiểm thử:
1. Dữ liệu hợp lệ
2. Giá trị thiếu
3. Dữ liệu trùng lặp
4. Giá trị ngoài miền hợp lệ
5. Outlier thu nhập hợp lệ
"""

import pandas as pd

from Lab3.data.scripts.data_preprocessing import (
    clean_customer_data,
    validate_clean_data,
)


def sample_data():
    """Tạo dữ liệu mẫu để kiểm thử."""
    return pd.DataFrame({
        "CustomerID": [1, 2, 3],
        "Gender": ["Male", "Female", "Male"],
        "Age": [20, 30, 40],
        "Annual Income (k$)": [30, 60, 90],
        "Spending Score (1-100)": [20, 50, 80],
    })


def test_valid_data():
    """Dữ liệu hợp lệ phải được giữ nguyên số dòng."""
    result = clean_customer_data(sample_data())

    assert len(result) == 3
    assert validate_clean_data(result)


def test_missing_values():
    """Dòng thiếu tuổi phải được loại bỏ."""
    df = sample_data()
    df.loc[0, "Age"] = None

    result = clean_customer_data(df)

    assert len(result) == 2
    assert result["age"].notna().all()


def test_duplicate_customer():
    """CustomerID trùng phải được xử lý."""
    df = sample_data()
    df = pd.concat(
        [df, df.iloc[[0]]],
        ignore_index=True
    )

    result = clean_customer_data(df)

    assert len(result) == 3
    assert result["customer_id"].is_unique


def test_invalid_age():
    """Tuổi âm không được chấp nhận."""
    df = sample_data()
    df.loc[0, "Age"] = -10

    result = clean_customer_data(df)

    assert len(result) == 2
    assert (result["age"] >= 0).all()


def test_invalid_spending_score():
    """Spending Score phải nằm trong khoảng 1-100."""
    df = sample_data()
    df.loc[0, "Spending Score (1-100)"] = 150

    result = clean_customer_data(df)

    assert len(result) == 2


def test_high_income_is_preserved():
    """Không tự động xóa khách hàng thu nhập cao."""
    df = sample_data()
    df.loc[0, "Annual Income (k$)"] = 137

    result = clean_customer_data(df)

    assert len(result) == 3
    assert 137 in result["annual_income"].values
