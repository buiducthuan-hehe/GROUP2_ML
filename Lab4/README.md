# Lab4 — MLP House Price Regression

## Run from GROUP2_ML root (Python 3.11 recommended)
```powershell
py -3.11 -m venv .venv-lab4
.\.venv-lab4\Scripts\python.exe -m pip install -r Lab4/requirements-lab4.txt
.\.venv-lab4\Scripts\python.exe -m Lab4.main
.\.venv-lab4\Scripts\python.exe -m pytest Lab4/tests -q
.\.venv-lab4\Scripts\python.exe -m streamlit run Lab4/scripts/demo_web.py
```
Boston Housing from OpenML, version 1. First run requires internet. Historical dataset includes ethically problematic variables; use only for classroom discussion, not real valuation. See https://scikit-learn.org/1.0/modules/generated/sklearn.datasets.load_boston.html. Consider California Housing with instructor approval.

Split: train 323, validation 81, test 102. All models train on 323 rows and use the same test set. StandardScaler fitted on train only. MLP: 13–32–16–1, ReLU, Adam, MSE, 100 epochs, batch 32. All four regressors are implemented from scratch using NumPy; scikit-learn is used only for data preparation and metrics. See docs/ML_algorithms. Reports and plots are generated only after running the pipeline. Raw data and model binaries remain local.
