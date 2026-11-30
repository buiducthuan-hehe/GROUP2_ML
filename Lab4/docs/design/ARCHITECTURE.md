# Pipeline
OpenML → CSV → train/validation/test → fit scaler on train → train four models → predictions on common test → metrics CSV and charts → HTML and Streamlit.
No test data is used for fitting. The validation set monitors MLP training. All baseline models use the same fitting rows.
