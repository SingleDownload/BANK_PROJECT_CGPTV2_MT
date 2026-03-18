
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import *

st.set_page_config(layout="wide")

st.title("🏦 Universal Bank - AI Marketing Dashboard")

df = pd.read_csv("UniversalBank.csv")

# Sidebar filters
st.sidebar.header("🔎 Filter Customers")
age = st.sidebar.slider("Age", int(df.Age.min()), int(df.Age.max()), (25,60))
income = st.sidebar.slider("Income", int(df.Income.min()), int(df.Income.max()), (20,150))

filtered = df[(df["Age"].between(age[0], age[1])) & (df["Income"].between(income[0], income[1]))]

# ---------------- DESCRIPTIVE ----------------
st.header("📊 Descriptive Analytics")

col1, col2, col3 = st.columns(3)
col1.metric("Total Customers", len(filtered))
col2.metric("Avg Income", round(filtered["Income"].mean(),2))
col3.metric("Loan Acceptance %", round(filtered["Personal Loan"].mean()*100,2))

st.markdown("Quick snapshot of selected customer segment.")

# Distribution plots
st.subheader("Customer Insights")

fig1 = px.histogram(filtered, x="Income", color="Personal Loan", title="Income Distribution vs Loan")
st.plotly_chart(fig1, use_container_width=True)

fig2 = px.box(filtered, x="Education", y="Income", color="Personal Loan",
              title="Income vs Education vs Loan")
st.plotly_chart(fig2, use_container_width=True)

fig3 = px.scatter(filtered, x="CCAvg", y="Income", color="Personal Loan",
                  title="Spending vs Income")
st.plotly_chart(fig3, use_container_width=True)

st.markdown("These charts help identify high-conversion customer segments visually.")

# Correlation heatmap
st.subheader("Correlation Heatmap")

fig, ax = plt.subplots(figsize=(10,6))
sns.heatmap(filtered.corr(), annot=True, cmap="coolwarm", ax=ax)
st.pyplot(fig)

st.markdown("Highlights relationships between features influencing loan acceptance.")

# ---------------- MODEL ----------------
st.header("🤖 Predictive Analytics")

df_model = df.drop(columns=["ID","ZIP Code"], errors='ignore')
X = df_model.drop("Personal Loan", axis=1)
y = df_model["Personal Loan"]

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.3,random_state=42)

models = {
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(),
    "Gradient Boosting": GradientBoostingClassifier()
}

results = []
roc_data = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:,1]

    results.append([
        name,
        accuracy_score(y_test,pred),
        precision_score(y_test,pred),
        recall_score(y_test,pred),
        f1_score(y_test,pred)
    ])

    fpr, tpr, _ = roc_curve(y_test, prob)
    roc_data[name] = (fpr, tpr, auc(fpr,tpr))

res_df = pd.DataFrame(results, columns=["Model","Accuracy","Precision","Recall","F1"])
st.dataframe(res_df)

st.markdown("Compare models to select best campaign targeting engine.")

# ROC
st.subheader("ROC Curve")
fig, ax = plt.subplots()

for name,(fpr,tpr,roc_auc) in roc_data.items():
    ax.plot(fpr,tpr,label=f"{name} (AUC={roc_auc:.2f})")

ax.plot([0,1],[0,1],'--')
ax.legend()
st.pyplot(fig)

# Confusion Matrix for RF
st.subheader("Confusion Matrix (Random Forest)")
rf = models["Random Forest"]
pred = rf.predict(X_test)

cm = confusion_matrix(y_test,pred)
cm_perc = cm/cm.sum()

fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt="d", ax=ax)
st.pyplot(fig)

st.write("Percentage Distribution")
st.write(pd.DataFrame(cm_perc))

# Feature importance
st.subheader("Feature Importance (Random Forest)")
imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
fig = px.bar(imp, title="Feature Importance")
st.plotly_chart(fig)

st.markdown("Top features help design hyper-targeted campaigns.")

# ---------------- PREDICTION ----------------
st.header("📂 Upload & Predict")

file = st.file_uploader("Upload CSV", type=["csv"])

if file:
    data = pd.read_csv(file)
    preds = rf.predict(data)
    data["Predicted Loan"] = preds

    st.write(data.head())

    st.download_button("Download Results", data.to_csv(index=False), "predictions.csv")
