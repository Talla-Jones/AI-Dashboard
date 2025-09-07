# dashboard.py
import streamlit as st
import pandas as pd
import pickle
import plotly.express as px

# Load trained model
with open("iris_model.pkl", "rb") as f:
    model = pickle.load(f)

st.title("🌸 Iris Flower Prediction Dashboard")

# Sidebar inputs
sepal_length = st.sidebar.slider("Sepal length (cm)", 4.0, 8.0, 5.0)
sepal_width = st.sidebar.slider("Sepal width (cm)", 2.0, 4.5, 3.0)
petal_length = st.sidebar.slider("Petal length (cm)", 1.0, 7.0, 4.0)
petal_width = st.sidebar.slider("Petal width (cm)", 0.1, 2.5, 1.0)

# Input data
features = pd.DataFrame([[sepal_length, sepal_width, petal_length, petal_width]],
                        columns=model.feature_names_in_)

# Prediction
prediction = model.predict(features)[0]
prediction_proba = model.predict_proba(features)[0]

# Show prediction
st.subheader("Predicted Species:")
st.write(["Setosa", "Versicolor", "Virginica"][prediction])

# Show probability chart
fig = px.bar(
    x=["Setosa", "Versicolor", "Virginica"],
    y=prediction_proba,
    labels={"x": "Species", "y": "Probability"},
    title="Prediction Probability"
)
st.plotly_chart(fig)
