"""Quản lý các thuật toán và siêu tham số của Project 1."""

from .multinomial_nb import create_model as create_multinomial_nb
from .complement_nb import create_model as create_complement_nb
from .logistic_regression import create_model as create_logistic
from .svm import create_model as create_svm


def model_zoo():
    """
    Trả về 4 thuật toán và lưới siêu tham số.

    Output:
        dict: {ten_mo_hinh: (model, param_grid)}
    """

    # Cấu hình TF-IDF dùng chung cho 4 thuật toán
    vec = {
        "tfidf__ngram_range": [(1, 1), (1, 2)],
        "tfidf__min_df": [1, 2]
    }

    return {
        "naive_bayes": (
            create_multinomial_nb(),
            {
                **vec,
                "clf__alpha": [0.01, 0.1, 0.5, 1.0]
            }
        ),

        "complement_nb": (
            create_complement_nb(),
            {
                **vec,
                "clf__alpha": [0.01, 0.1, 0.5, 1.0]
            }
        ),

        "logistic": (
            create_logistic(),
            {
                **vec,
                "clf__C": [0.1, 1, 10, 100]
            }
        ),

        "svm": (
            create_svm(),
            {
                **vec,
                "clf__C": [0.1, 1, 10]
            }
        )
    }