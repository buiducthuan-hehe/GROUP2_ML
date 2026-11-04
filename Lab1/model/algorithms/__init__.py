"""Danh mục các mô hình tự hiện thực; giữ API model_zoo() của Lab1.

CHÚ Ý: Đổi model_zoo sẽ đổi thuật toán thật sự dùng trong training.
GridSearchCV vẫn có thể dùng để so sánh/tìm siêu tham số, KHÔNG dùng sklearn
để tính các phép toán fit()/predict() của bốn bộ phân loại.
"""
from .multinomial_nb import MyMultinomialNB
from .complement_nb import MyComplementNB
from .logistic_regression import MyLogisticRegression
from .svm import MyLinearSVM


def model_zoo():
    vec = {
        'tfidf__ngram_range': [(1, 1), (1, 2)],
        'tfidf__min_df': [1, 2],
    }
    return {
        'naive_bayes': (MyMultinomialNB(), {**vec, 'clf__alpha': [0.01, 0.1, 0.5, 1.0]}),
        'complement_nb': (MyComplementNB(), {**vec, 'clf__alpha': [0.01, 0.1, 0.5, 1.0]}),
        'logistic': (MyLogisticRegression(), {**vec, 'clf__C': [0.1, 1, 10, 100]}),
        'svm': (MyLinearSVM(), {**vec, 'clf__C': [0.1, 1, 10]}),
    }


__all__ = ['MyMultinomialNB', 'MyComplementNB', 'MyLogisticRegression', 'MyLinearSVM', 'model_zoo']
