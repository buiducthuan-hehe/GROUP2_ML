"""One shared configuration for Lab 2. Change data selection ONLY here."""
import pandas as pd

SEED = 42
STORES = [1, 2, 3, 4, 5, 6]
FAMILIES = [
    "GROCERY I", "BEVERAGES", "PRODUCE",
    "CLEANING", "DAIRY", "BREAD/BAKERY",
]
TRAIN_START = pd.Timestamp("2017-03-01")
TRAIN_END = pd.Timestamp("2017-07-31")
TEST_START = pd.Timestamp("2017-08-01")
HORIZON = 14
FOLDS = [pd.Timestamp(d) for d in ["2017-06-20", "2017-07-04", "2017-07-18"]]
TRAIN_WINDOWS = 6
KEYS = ["store_nbr", "family"]
NUMERIC = [
    "onpromotion", "day_of_week", "is_weekend", "mean_7", "mean_14",
    "same_weekday_mean", "same_weekday_latest", "trend_7",
]
CATEGORICAL = KEYS
FEATURES = NUMERIC + CATEGORICAL
