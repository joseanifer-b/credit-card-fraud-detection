import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, confusion_matrix, classification_report
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------
# Streamlit Configuration
# -------------------------
st.set_page_config(page_title="Credit Card Fraud Detection", layout="wide")
st.title("💳 Credit Card Fraud Detection System")
st.write("Machine Learning based Fraud Detection")

# -------------------------
# Load Dataset
# -------------------------
@st.cache_data
def load_data():
    return pd.read_csv("creditcard.csv")

data = load_data()

# -------------------------
# Dataset Overview
# -------------------------
st.subheader("📊 Dataset Overview")
st.write(data.head())
st.write("Dataset Shape:", data.shape)

st.write("Class Distribution (0 = Legit, 1 = Fraud)")
st.bar_chart(data["Class"].value_counts())

# -------------------------
# Feature & Target Split
# -------------------------
X = data.drop("Class", axis=1)
y = data["Class"]

# -------------------------
# Train-Test Split
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -------------------------
# Feature Scaling
# -------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -------------------------
# Handle Class Imbalance using SMOTE
# -------------------------
st.subheader("⚖️ Handling Class Imbalance (SMOTE)")
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

st.write("Before SMOTE:", np.bincount(y_train))
st.write("After SMOTE:", np.bincount(y_train_res))

# -------------------------
# Model Training
# -------------------------
st.subheader("🧠 Model Training (Logistic Regression)")
model = LogisticRegression(max_iter=1000)
model.fit(X_train_res, y_train_res)

# -------------------------
# Model Evaluation
# -------------------------
st.subheader("📈 Model Evaluation")

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

roc_auc = roc_auc_score(y_test, y_prob)
st.write(f"**ROC-AUC Score:** {roc_auc:.4f}")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots()
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Legit", "Fraud"],
    yticklabels=["Legit", "Fraud"]
)
plt.xlabel("Predicted")
plt.ylabel("Actual")
st.pyplot(fig)

# Classification Report
st.text("Classification Report:")
st.text(classification_report(y_test, y_pred))

# -------------------------
# Real-Time Fraud Detection Simulation
# -------------------------
st.subheader("⚡ Real-Time Transaction Detection")

sample_idx = st.slider(
    "Select Transaction Index",
    0,
    len(X_test) - 1,
    0
)

sample = X_test[sample_idx].reshape(1, -1)
prediction = model.predict(sample)[0]
probability = model.predict_proba(sample)[0][1]

if prediction == 1:
    st.error(f"🚨 Fraudulent Transaction Detected (Probability: {probability:.2f})")
else:
    st.success(f"✅ Legitimate Transaction (Fraud Probability: {probability:.2f})")
