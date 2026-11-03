from sklearn.svm import LinearSVC
from Lab1.config import SEED


def create_model():
    return LinearSVC(
        random_state=SEED
    )
