import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

st.title("Universal Bank Loan Predictor")

data = pd.read_csv("train_data.csv")
X = data.drop(columns=["Personal Loan","ID","ZIPCode"])
y = data["Personal Loan"]

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

model = RandomForestClassifier()
model.fit(X_train,y_train)

st.subheader("Upload Test File")
file = st.file_uploader("Upload CSV",type=["csv"])

if file:
    test = pd.read_csv(file)
    preds = model.predict(test.drop(columns=["ID","ZIPCode"]))
    test["Predicted Personal Loan"]=preds
    st.write(test.head())
    test.to_csv("predictions.csv",index=False)
    st.success("Downloaded predictions.csv")
