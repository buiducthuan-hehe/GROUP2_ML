"""Ket noi 4 class TU VIET voi Training / Pipeline / GridSearchCV."""
from .multinomial_nb import MyMultinomialNB
from .complement_nb import MyComplementNB
from .logistic_regression import MyLogisticRegression
from .svm import MyLinearSVM


def model_zoo():
    """Ten va grid cu: clf__alpha / clf__C de Training khong can doi giao dien."""
    vec = {"tfidf__ngram_range": [(1, 1), (1, 2)], "tfidf__min_df": [1, 2]}
    return {
        "naive_bayes": (MyMultinomialNB(), {**vec, "clf__alpha": [0.01, 0.1, 0.5, 1.0]}),
        "complement_nb": (MyComplementNB(), {**vec, "clf__alpha": [0.01, 0.1, 0.5, 1.0]}),
        "logistic": (MyLogisticRegression(), {**vec, "clf__C": [0.1, 1, 10, 100]}),
        "svm": (MyLinearSVM(), {**vec, "clf__C": [0.1, 1, 10]}),
    }
