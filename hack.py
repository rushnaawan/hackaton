# ===============================
# AI Resume Screening Dashboard
# ===============================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# -------------------------------
# Page Config
# -------------------------------
st.set_page_config(
    page_title="AI Resume Screening Dashboard",
    layout="wide"
)

st.title("📄 AI-Powered Resume Screening Dashboard")

# -------------------------------
# Upload Dataset (NO PATH ERRORS)
# -------------------------------
uploaded_file = st.file_uploader(
    "Upload AI_Resume_Screening CSV file",
    type="csv"
)

if uploaded_file is None:
    st.warning("Please upload the CSV file to continue.")
    st.stop()

@st.cache_data
def load_data(file):
    df = pd.read_csv(file)

    # Normalize column names (CRITICAL FIX)
    df.columns = (
        df.columns
        .str.strip()
        .str.replace(" ", "_")
        .str.replace("(", "")
        .str.replace(")", "")
    )
    return df

df = load_data("archive\AI_Resume_Screening.csv")
st.success("Dataset Loaded Successfully!")

# -------------------------------
# Dataset Preview
# -------------------------------
st.subheader("Dataset Preview")
st.dataframe(df.head())

# -------------------------------
# Dataset Info
# -------------------------------
st.subheader("Dataset Information")
st.write(f"**Rows:** {df.shape[0]}")
st.write(f"**Columns:** {df.shape[1]}")
st.write("**Column Names:**")
st.write(list(df.columns))

# -------------------------------
# Missing Values
# -------------------------------
st.subheader("Missing Values Analysis")
missing = df.isnull().sum()
st.write(missing[missing > 0])

if "Certifications" in df.columns:
    df["Certifications"] = df["Certifications"].fillna("None")

# -------------------------------
# Duplicate Records
# -------------------------------
st.subheader("Duplicate Records")
duplicates = df.duplicated().sum()
st.write(f"Duplicate rows: {duplicates}")

if duplicates > 0:
    df.drop_duplicates(inplace=True)
    st.success("Duplicates removed.")

# -------------------------------
# Feature Types
# -------------------------------
numerical_cols = df.select_dtypes(include=np.number).columns.tolist()
categorical_cols = df.select_dtypes(include="object").columns.tolist()

st.subheader("Feature Types")
st.write("**Numerical Columns:**", numerical_cols)
st.write("**Categorical Columns:**", categorical_cols)

# -------------------------------
# Numerical Distributions
# -------------------------------
st.subheader("Numerical Feature Distributions")

for col in numerical_cols:
    st.markdown(f"### {col}")
    fig, ax = plt.subplots()
    sns.histplot(df[col].dropna(), bins=20, kde=True, ax=ax)
    st.pyplot(fig)

# -------------------------------
# Categorical Distributions
# -------------------------------
st.subheader("Categorical Feature Distributions")

for col in categorical_cols:
    st.markdown(f"### {col}")
    top_values = df[col].value_counts().head(10)
    fig, ax = plt.subplots()
    sns.countplot(
        y=col,
        data=df,
        order=top_values.index,
        ax=ax
    )
    st.pyplot(fig)

# -------------------------------
# Recruiter Decision Analysis
# -------------------------------
if "Recruiter_Decision" in df.columns:
    st.subheader("Recruiter Decision Distribution")
    decision_counts = df["Recruiter_Decision"].value_counts()
    st.bar_chart(decision_counts)

# -------------------------------
# AI Score vs Decision
# -------------------------------
if "AI_Score_0-100" in df.columns and "Recruiter_Decision" in df.columns:
    st.subheader("AI Score vs Recruiter Decision")
    fig, ax = plt.subplots()
    sns.boxplot(
        data=df,
        x="Recruiter_Decision",
        y="AI_Score_0-100",
        ax=ax
    )
    st.pyplot(fig)

# ===============================
# MACHINE LEARNING SECTION
# ===============================
st.title("🤖 Logistic Regression Model")
import pandas as pd
from sklearn.model_selection import train_test_split

# =========================
# 1️⃣ Load your dataset
# =========================
data = pd.read_csv("resume_data.csv")   # change file name if needed

# =========================
# 2️⃣ Define target column
# =========================
TARGET_COL = "Shortlisted"   # change if your column name is different

# =========================
# 3️⃣ Remove rows with NaN in target (CRITICAL STEP)
# =========================
data = data.dropna(subset=[TARGET_COL])

# =========================
# 4️⃣ Separate features and target
# =========================
X = data.drop(columns=[TARGET_COL])
y = data[TARGET_COL]

# =========================
# 5️⃣ Final safety checks
# =========================
assert y.isna().sum() == 0, "Target contains NaN values"
assert y.nunique() > 1, "Target must have at least 2 classes"

print("Class distribution:\n", y.value_counts())

# =========================
# 6️⃣ Train-Test Split (NO ERROR)
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Train/Test split successful!")

# -------------------------------
# Target Variable
# -------------------------------
df["Shortlisted"] = (
    df["Recruiter_Decision"]
    .str.lower()
    .map({"shortlisted": 1, "rejected": 0})
)

# -------------------------------
# Feature Engineering
# -------------------------------
df["Skills_Count"] = df["Skills"].astype(str).apply(
    lambda x: len(x.split(","))
)

features = [
    "Experience_Years",
    "Salary_Expectation_$",
    "Projects_Count",
    "AI_Score_0-100",
    "Skills_Count"
]

# Keep only existing columns
features = [f for f in features if f in df.columns]

X = df[features].fillna(df[features].median())
y = df["Shortlisted"]

# -------------------------------
# Train-Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -------------------------------
# Scaling
# -------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -------------------------------
# Model Training
# -------------------------------
model = LogisticRegression()
model.fit(X_train_scaled, y_train)

# -------------------------------
# Evaluation
# -------------------------------
y_pred = model.predict(X_test_scaled)

st.subheader("Model Performance")
st.write(f"**Accuracy:** {accuracy_score(y_test, y_pred):.2f}")
st.text("Classification Report:")
st.text(classification_report(y_test, y_pred))

st.success("✅ Dashboard ran successfully without errors!")
