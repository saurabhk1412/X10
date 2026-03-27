
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc
from sklearn.cluster import KMeans
from mlxtend.frequent_patterns import apriori, association_rules

st.set_page_config(layout="wide")

st.title("🎮 Gaming Customer Intelligence Dashboard")

uploaded_file = st.file_uploader("Upload Dataset", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
else:
    df = pd.read_csv("gaming_survey_dataset.csv")

st.subheader("📊 Descriptive Analysis")

fig1 = px.histogram(df, x="Age", color="Gender", title="Age Distribution")
st.plotly_chart(fig1)

fig2 = px.histogram(df, x="Income", title="Income Distribution")
st.plotly_chart(fig2)

fig3 = px.box(df, x="Gamer_Type", y="Spending_Score", color="Gamer_Type", title="Spending by Gamer Type")
st.plotly_chart(fig3)

st.subheader("🔍 Diagnostic Analysis")

pivot = pd.crosstab(df["Platform"], df["Likelihood"])
st.dataframe(pivot)

st.subheader("🤖 Classification")

X = df.drop(columns=["Likelihood"])
X = pd.get_dummies(X)
y = df["Likelihood"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

clf = RandomForestClassifier()
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)

st.write("Accuracy:", accuracy_score(y_test, y_pred))
st.write("Precision:", precision_score(y_test, y_pred, average='weighted'))
st.write("Recall:", recall_score(y_test, y_pred, average='weighted'))
st.write("F1 Score:", f1_score(y_test, y_pred, average='weighted'))

st.subheader("🧩 Clustering")

kmeans = KMeans(n_clusters=4)
df["Cluster"] = kmeans.fit_predict(X)

fig4 = px.scatter(df, x="Spending_Score", y="Engagement_Score", color=df["Cluster"].astype(str), title="Customer Segments")
st.plotly_chart(fig4)

st.subheader("🛒 Association Rules")

basket = df[["Interest_Keycaps","Interest_DeskMat","Interest_Cable","Interest_Keyboard","Interest_Bundle"]]
freq = apriori(basket, min_support=0.1, use_colnames=True)
rules = association_rules(freq, metric="confidence", min_threshold=0.5)

st.dataframe(rules[["antecedents","consequents","confidence","lift"]])

st.subheader("📈 Regression")

y_reg = df["Spending_Score"]
X_reg = pd.get_dummies(df.drop(columns=["Spending_Score","Likelihood","Cluster"]))

X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X_reg, y_reg, test_size=0.2)

reg = RandomForestRegressor()
reg.fit(X_train_r, y_train_r)

preds = reg.predict(X_test_r)

st.write("Sample Predictions:", preds[:10])

st.subheader("📂 Upload New Customers")

new_file = st.file_uploader("Upload New Customer Data", type=["csv"], key="new")

if new_file:
    new_df = pd.read_csv(new_file)
    new_X = pd.get_dummies(new_df)
    new_X = new_X.reindex(columns=X.columns, fill_value=0)

    pred = clf.predict(new_X)
    prob = clf.predict_proba(new_X).max(axis=1)

    new_df["Prediction"] = pred
    new_df["Probability"] = prob

    st.dataframe(new_df)
