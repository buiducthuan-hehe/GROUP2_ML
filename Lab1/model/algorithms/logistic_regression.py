from sklearn.linear_model import LogisticRegression
from Lab1.config import SEED


def create_model():
    return LogisticRegression(
        max_iter=2000,
        random_state=SEED
    )
