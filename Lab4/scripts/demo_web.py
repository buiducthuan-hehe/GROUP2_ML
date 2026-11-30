import streamlit as st
import pandas as pd
import joblib
from Lab4.paths import MODELS, RAW, RESULT

def main():
    st.set_page_config(page_title='Lab4 House Prices',layout='wide')
    st.title('Lab4 — House Price Regression')
    st.warning('Historical classroom demonstration only. Not a real property valuation tool.')
    scaler = joblib.load(MODELS/'scaler.joblib')
    df = pd.read_csv(RAW/'boston.csv')
    st.dataframe(pd.read_csv(RESULT/'metrics.csv'))
    values = {}
    with st.form('house'):
        cols = st.columns(3)
        for i,name in enumerate(scaler.feature_names_in_):
            values[name] = cols[i%3].number_input(name, value=float(df[name].median()), format='%.4f')
        submitted = st.form_submit_button('Predict')
    if submitted:
        X = scaler.transform(pd.DataFrame([values],columns=scaler.feature_names_in_))
        for name in ['linear_regression','decision_tree','random_forest','mlp']:
            model = joblib.load(MODELS/f'{name}.joblib')
            st.metric(name, f'{float(model.predict(X).reshape(-1)[0]):.2f} thousand USD')

if __name__ == '__main__':
    main()
