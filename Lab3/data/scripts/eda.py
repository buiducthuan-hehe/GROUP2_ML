
"""
LAB 3 - EXPLORATORY DATA ANALYSIS (EDA)
Role A: Data Engineer

Chức năng:
1. Thống kê mô tả dữ liệu khách hàng.
2. Phân tích phân phối các đặc trưng.
3. Phát hiện outliers bằng phương pháp IQR.
4. Phân tích tương quan giữa các đặc trưng.
5. Xuất biểu đồ và báo cáo EDA.

Không thay đổi dataset gốc.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from Lab3.paths import FIGURES_DIR, EVAL_RESULT_DIR
from Lab3.data.scripts.data_collection import (
    load_dataset,
    validate_columns,
)

# Các đặc trưng số cần phân tích
NUMERIC_COLUMNS = [
    "Age",
    "Annual Income (k$)",
    "Spending Score (1-100)",
]

sns.set_theme(style="whitegrid")


def descriptive_statistics(df):
    """Thống kê tổng quan dữ liệu."""
    print("\n========== DESCRIPTIVE STATISTICS ==========")
    print(df[NUMERIC_COLUMNS].describe())

    print("\nGender distribution:")
    print(df["Gender"].value_counts())

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate rows:", df.duplicated().sum())

    print(
        "Duplicate CustomerID:",
        df["CustomerID"].duplicated().sum()
    )


def analyze_outliers(df):
    """
    Phát hiện outliers bằng IQR.

    IQR = Q3 - Q1
    Lower Bound = Q1 - 1.5 * IQR
    Upper Bound = Q3 + 1.5 * IQR
    """
    results = []

    print("\n========== OUTLIER ANALYSIS ==========")

    for col in NUMERIC_COLUMNS:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outliers = df[
            (df[col] < lower_bound)
            | (df[col] > upper_bound)
        ]

        results.append({
            "feature": col,
            "Q1": q1,
            "Q3": q3,
            "IQR": iqr,
            "lower_bound": lower_bound,
            "upper_bound": upper_bound,
            "outlier_count": len(outliers),
        })

        print(
            f"{col}: {len(outliers)} outliers "
            f"(range: {lower_bound:.2f} "
            f"to {upper_bound:.2f})"
        )

    return pd.DataFrame(results)


def plot_gender_distribution(df):
    """Biểu đồ số lượng khách hàng theo giới tính."""
    fig, ax = plt.subplots(figsize=(7, 5))

    sns.countplot(
        data=df,
        x="Gender",
        ax=ax
    )

    ax.set_title("Customer Gender Distribution")
    ax.set_xlabel("Gender")
    ax.set_ylabel("Number of Customers")

    fig.tight_layout()
    fig.savefig(
        FIGURES_DIR / "01_gender_distribution.png",
        dpi=150
    )
    plt.close(fig)


def plot_histograms(df):
    """Biểu đồ phân phối ba đặc trưng số."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for ax, col in zip(axes, NUMERIC_COLUMNS):
        sns.histplot(
            df[col],
            bins=15,
            kde=True,
            ax=ax
        )
        ax.set_title(col)

    fig.tight_layout()
    fig.savefig(
        FIGURES_DIR / "02_numeric_distributions.png",
        dpi=150
    )
    plt.close(fig)


def plot_boxplots(df):
    """Biểu đồ hỗ trợ nhận diện outliers."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for ax, col in zip(axes, NUMERIC_COLUMNS):
        sns.boxplot(y=df[col], ax=ax)
        ax.set_title(col)

    fig.tight_layout()
    fig.savefig(
        FIGURES_DIR / "03_boxplots.png",
        dpi=150
    )
    plt.close(fig)


def plot_income_spending(df):
    """Trực quan quan hệ thu nhập và điểm chi tiêu."""
    fig, ax = plt.subplots(figsize=(8, 6))

    sns.scatterplot(
        data=df,
        x="Annual Income (k$)",
        y="Spending Score (1-100)",
        hue="Gender",
        ax=ax
    )

    ax.set_title("Annual Income vs Spending Score")

    fig.tight_layout()
    fig.savefig(
        FIGURES_DIR / "04_income_vs_spending.png",
        dpi=150
    )
    plt.close(fig)


def plot_correlation(df):
    """Phân tích tương quan tuyến tính bằng Pearson."""
    correlation = df[NUMERIC_COLUMNS].corr()

    print("\n========== CORRELATION MATRIX ==========")
    print(correlation)

    fig, ax = plt.subplots(figsize=(7, 5))

    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        ax=ax
    )

    ax.set_title("Feature Correlation Matrix")

    fig.tight_layout()
    fig.savefig(
        FIGURES_DIR / "05_correlation_heatmap.png",
        dpi=150
    )
    plt.close(fig)

    return correlation


def main():
    print("LAB 3 - CUSTOMER DATA EDA")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_RESULT_DIR.mkdir(parents=True, exist_ok=True)

    # Bước 1: Đọc và kiểm tra dữ liệu.
    df = load_dataset()
    validate_columns(df)

    # Bước 2: Thống kê mô tả.
    descriptive_statistics(df)

    # Bước 3: Phát hiện outliers.
    outlier_report = analyze_outliers(df)

    # Bước 4: Tạo các biểu đồ.
    plot_gender_distribution(df)
    plot_histograms(df)
    plot_boxplots(df)
    plot_income_spending(df)

    # Bước 5: Phân tích tương quan.
    correlation = plot_correlation(df)

    # Bước 6: Xuất kết quả dạng CSV.
    outlier_report.to_csv(
        EVAL_RESULT_DIR / "eda_outliers.csv",
        index=False
    )

    correlation.to_csv(
        EVAL_RESULT_DIR / "eda_correlation.csv"
    )

    print("\n========== EDA COMPLETED ==========")
    print("Total customers:", len(df))
    print("Figures saved to:", FIGURES_DIR)
    print("Reports saved to:", EVAL_RESULT_DIR)


if __name__ == "__main__":
    main()
