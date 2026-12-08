import io
import zipfile
import requests
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)

# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="Poverty Analytics & Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main {background-color: #f7f9fc;}
    .block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
    div[data-testid="stMetric"] {
        background: white; padding: 16px; border-radius: 12px;
        border: 1px solid #e8edf3;
    }
    .hero {
        padding: 25px; border-radius: 16px; color: white;
        background: linear-gradient(110deg, #123b5d, #167d8d);
        margin-bottom: 20px;
    }
    .small-note {color: #65758b; font-size: 0.9rem;}
</style>
""", unsafe_allow_html=True)

DATA_URL = "https://github.com/r18440140-lang/poverty/archive/refs/heads/main.zip"
DATA_FILE = "poverty_dataset_clean.csv"
TARGET = "High_Poverty_2021"
FEATURES = [
    "Region", "Geo_Level", "Threshold_2018", "Poor_Families_2018",
    "CV_2018", "SE_2018", "CI_Lower_2018", "CI_Upper_2018"
]
NUMERIC_FEATURES = [
    "Geo_Level", "Threshold_2018", "Poor_Families_2018",
    "CV_2018", "SE_2018", "CI_Lower_2018", "CI_Upper_2018"
]
CATEGORICAL_FEATURES = ["Region"]

# ---------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_remote_data():
    response = requests.get(DATA_URL, timeout=45)
    response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        matches = [n for n in archive.namelist() if n.endswith(DATA_FILE)]
        if not matches:
            raise FileNotFoundError(f"{DATA_FILE} was not found in the downloaded repository.")
        with archive.open(matches[0]) as csv_file:
            return pd.read_csv(csv_file)

@st.cache_data(show_spinner=False)
def prepare_data(df):
    df = df.copy()
    for col in FEATURES + [TARGET, "Poor_Families_2021", "Threshold_2021", "Poor_Families_2018"]:
        if col in df.columns and col != "Region":
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "Region" in df.columns:
        df["Region"] = df["Region"].fillna("Unknown").astype(str)
    return df

def make_models():
    # Dense one-hot output is used so GaussianNB can consume the transformed matrix.
    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # compatibility with older scikit-learn releases
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)

    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", encoder)
            ]), CATEGORICAL_FEATURES),
            ("numeric", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]), NUMERIC_FEATURES)
        ],
        remainder="drop"
    )

    estimators = {
        "Gaussian Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(random_state=42, class_weight="balanced"),
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=42, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=250, random_state=42, class_weight="balanced",
            min_samples_leaf=2
        ),
        "Support Vector Machine": SVC(
            probability=True, random_state=42, class_weight="balanced"
        )
    }
    return {
        name: Pipeline([("preprocessor", preprocessor), ("classifier", estimator)])
        for name, estimator in estimators.items()
    }

@st.cache_resource(show_spinner="Training and evaluating the machine learning models...")
def train_models(data, test_size):
    model_data = data[FEATURES + [TARGET]].dropna(subset=[TARGET]).copy()
    model_data[TARGET] = pd.to_numeric(model_data[TARGET], errors="coerce")
    model_data = model_data.dropna(subset=[TARGET])
    model_data = model_data[model_data[TARGET].isin([0, 1])]
    if model_data.empty:
        raise ValueError(f"No usable binary values (0 and 1) were found in {TARGET}.")
    y = model_data[TARGET].astype(int)
    X = model_data[FEATURES].copy()

    if y.nunique() != 2 or y.value_counts().min() < 2:
        raise ValueError("The target must contain at least two classes, with at least two records in each class.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    trained = {}
    rows = []
    details = {}
    for name, model in make_models().items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        prob = model.predict_proba(X_test)[:, 1]
        auc_value = roc_auc_score(y_test, prob)
        trained[name] = model
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1-Score": f1_score(y_test, pred, zero_division=0),
            "ROC-AUC": auc_value
        })
        details[name] = {
            "pred": pred, "prob": prob,
            "matrix": confusion_matrix(y_test, pred, labels=[0, 1]),
            "report": classification_report(y_test, pred, labels=[0, 1],
                                            target_names=["Low Poverty", "High Poverty"],
                                            zero_division=0, output_dict=True)
        }
    return trained, pd.DataFrame(rows), details, X_test, y_test, model_data

# ---------------------------------------------------------
# SIDEBAR / NAVIGATION
# ---------------------------------------------------------
st.sidebar.title("📊 Poverty Analytics")
st.sidebar.caption("Descriptive • Predictive • Model Evaluation")
page = st.sidebar.radio(
    "NAVIGATION",
    ["Overview", "Descriptive Analytics", "Predictive Analytics",
     "Model Comparison", "ROC Curve & Confusion Matrix", "Dataset"]
)
st.sidebar.divider()
st.sidebar.subheader("Data source")
uploaded = st.sidebar.file_uploader("Upload a poverty CSV file (optional)", type=["csv"])
test_size_pct = st.sidebar.select_slider(
    "Testing data (%)", options=[10, 15, 20, 25, 30], value=20
)
st.sidebar.caption("Default dataset: the poverty repository used in the supplied notebook.")

# Load data
try:
    if uploaded is not None:
        raw_df = pd.read_csv(uploaded)
        source_label = "Uploaded CSV"
    else:
        with st.spinner("Loading the poverty dataset..."):
            raw_df = load_remote_data()
        source_label = "GitHub poverty dataset"
    df = prepare_data(raw_df)
except Exception as exc:
    st.error("The dataset could not be loaded.")
    st.exception(exc)
    st.info("You can upload poverty_dataset_clean.csv using the uploader in the sidebar.")
    st.stop()

missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
if missing:
    st.error("The selected dataset does not contain all required model columns.")
    st.write("Missing columns:", missing)
    st.write("Available columns:", list(df.columns))
    st.stop()

try:
    models, comparison, model_details, X_test, y_test, model_data = train_models(
        df, test_size_pct / 100
    )
except Exception as exc:
    st.error("The machine-learning models could not be trained with this dataset.")
    st.exception(exc)
    st.stop()

best_row = comparison.sort_values("F1-Score", ascending=False).iloc[0]
regional = df[df.get("Geo_Level", pd.Series(index=df.index, dtype=float)) == 1].copy()
if regional.empty and "Region" in df.columns:
    regional = df.copy()

# ---------------------------------------------------------
# OVERVIEW
# ---------------------------------------------------------
if page == "Overview":
    st.markdown("""
    <div class="hero">
      <h1 style="margin:0;">Poverty Data Analytics & Prediction</h1>
      <p style="margin:8px 0 0 0;">An interactive dashboard for exploring regional poverty indicators
      and evaluating machine-learning models.</p>
    </div>
    """, unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dataset records", f"{len(df):,}")
    c2.metric("Regional records", f"{len(regional):,}")
    c3.metric("Model features", len(FEATURES))
    c4.metric("Best F1 model", str(best_row["Model"]))
    st.subheader("Analytics at a glance")
    left, right = st.columns(2)
    with left:
        if "Poor_Families_2021" in regional.columns:
            chart = regional.groupby("Region", as_index=False)["Poor_Families_2021"].sum()
            chart = chart.sort_values("Poor_Families_2021", ascending=False).head(12)
            st.markdown("**Poor families by region (2021)**")
            st.bar_chart(chart.set_index("Region")["Poor_Families_2021"])
    with right:
        st.markdown("**Model performance (F1-score)**")
        st.bar_chart(comparison.set_index("Model")["F1-Score"])
    st.subheader("Model performance snapshot")
    st.dataframe(comparison.style.format({
        "Accuracy": "{:.3f}", "Precision": "{:.3f}", "Recall": "{:.3f}",
        "F1-Score": "{:.3f}", "ROC-AUC": "{:.3f}"
    }), use_container_width=True, hide_index=True)
    st.caption(f"Data source: {source_label}. Best model is selected by F1-score on the held-out test set.")

# ---------------------------------------------------------
# DESCRIPTIVE ANALYTICS
# ---------------------------------------------------------
elif page == "Descriptive Analytics":
    st.title("Descriptive Analytics")
    st.write("Explore the distribution and patterns of poverty indicators in the dataset.")
    if "Poor_Families_2021" in df.columns:
        values = pd.to_numeric(df["Poor_Families_2021"], errors="coerce").dropna()
        a, b, c = st.columns(3)
        a.metric("Total poor-family values", f"{values.sum():,.2f}")
        b.metric("Average record value", f"{values.mean():,.2f}")
        c.metric("Highest record value", f"{values.max():,.2f}")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Poor families by region — 2021")
        if {"Region", "Poor_Families_2021"}.issubset(regional.columns):
            bar = regional.groupby("Region")["Poor_Families_2021"].sum().sort_values(ascending=False)
            st.bar_chart(bar)
        else:
            st.warning("Region or Poor_Families_2021 is not available.")
    with col2:
        st.subheader("Regional share — 2021")
        if {"Region", "Poor_Families_2021"}.issubset(regional.columns):
            pie = regional.groupby("Region")["Poor_Families_2021"].sum()
            pie = pie[pie > 0].sort_values(ascending=False)
            if len(pie) > 8:
                pie = pd.concat([pie.head(7), pd.Series({"Other regions": pie.iloc[7:].sum()})])
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.pie(pie.values, labels=pie.index, autopct="%1.1f%%",
                   startangle=140, wedgeprops={"width": 0.42})
            ax.set_title("Distribution of poor families (2021)")
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
    st.subheader("Poverty threshold vs. poor families — 2021")
    if {"Threshold_2021", "Poor_Families_2021"}.issubset(df.columns):
        scatter_df = df[["Threshold_2021", "Poor_Families_2021"]].apply(
            pd.to_numeric, errors="coerce").dropna()
        scatter_df = scatter_df[scatter_df["Poor_Families_2021"] >= 85]
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.scatterplot(data=scatter_df, x="Threshold_2021", y="Poor_Families_2021",
                        alpha=0.7, ax=ax)
        ax.set_title("Poverty threshold vs. poor families (2021, values 85 and above)")
        ax.grid(alpha=0.25)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    else:
        st.info("The dataset does not include both 2021 scatterplot columns.")
    if {"Poor_Families_2018", "Poor_Families_2021"}.issubset(regional.columns):
        st.subheader("2018 vs. 2021 poor families by region")
        compare = regional.groupby("Region")[["Poor_Families_2018", "Poor_Families_2021"]].sum()
        st.bar_chart(compare)

# ---------------------------------------------------------
# PREDICTIVE ANALYTICS
# ---------------------------------------------------------
elif page == "Predictive Analytics":
    st.title("Predictive Analytics")
    st.write("Enter poverty indicators to estimate the High_Poverty_2021 class.")
    st.warning("This is a machine-learning estimate based on historical dataset patterns, not an official poverty classification.")
    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        regions = sorted(df["Region"].dropna().astype(str).unique().tolist())
        with col1:
            region = st.selectbox("Region", regions)
            geo_level = st.number_input("Geographical level", min_value=0, value=1, step=1)
            threshold = st.number_input("Poverty threshold (2018)", value=float(df["Threshold_2018"].median()))
            poor_families = st.number_input("Poor families (2018)", min_value=0.0,
                                            value=float(df["Poor_Families_2018"].median()))
        with col2:
            cv = st.number_input("Coefficient of variation (2018)", value=float(df["CV_2018"].median()))
            se = st.number_input("Standard error (2018)", value=float(df["SE_2018"].median()))
            ci_lower = st.number_input("Confidence interval lower (2018)", value=float(df["CI_Lower_2018"].median()))
            ci_upper = st.number_input("Confidence interval upper (2018)", value=float(df["CI_Upper_2018"].median()))
        selected_model = st.selectbox("Prediction model", list(models.keys()))
        submitted = st.form_submit_button("Predict poverty level", type="primary", use_container_width=True)
    if submitted:
        input_row = pd.DataFrame([{
            "Region": region, "Geo_Level": geo_level, "Threshold_2018": threshold,
            "Poor_Families_2018": poor_families, "CV_2018": cv, "SE_2018": se,
            "CI_Lower_2018": ci_lower, "CI_Upper_2018": ci_upper
        }], columns=FEATURES)
        chosen_model = models[selected_model]
        prediction = int(chosen_model.predict(input_row)[0])
        probability = chosen_model.predict_proba(input_row)[0]
        class_index = list(chosen_model.classes_).index(prediction)
        confidence = probability[class_index] * 100
        if prediction == 1:
            st.error("Prediction: HIGH POVERTY (Class 1)")
        else:
            st.success("Prediction: LOW POVERTY (Class 0)")
        m1, m2 = st.columns(2)
        m1.metric("Model", selected_model)
        m2.metric("Predicted class confidence", f"{confidence:.2f}%")
        st.write({
            "Low poverty probability": f"{probability[list(chosen_model.classes_).index(0)] * 100:.2f}%",
            "High poverty probability": f"{probability[list(chosen_model.classes_).index(1)] * 100:.2f}%"
        })

# ---------------------------------------------------------
# MODEL COMPARISON
# ---------------------------------------------------------
elif page == "Model Comparison":
    st.title("Machine Learning Model Comparison")
    st.write("All models use the same stratified train-test split for a fair comparison.")
    st.dataframe(
        comparison.sort_values("F1-Score", ascending=False).style.format({
            "Accuracy": "{:.4f}", "Precision": "{:.4f}", "Recall": "{:.4f}",
            "F1-Score": "{:.4f}", "ROC-AUC": "{:.4f}"
        }).highlight_max(axis=0, subset=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]),
        use_container_width=True, hide_index=True
    )
    metric = st.selectbox("Compare metric", ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"])
    st.bar_chart(comparison.set_index("Model")[metric])
    st.success(f"Highest F1-score: {best_row['Model']} ({best_row['F1-Score']:.4f})")
    st.caption("The highest score does not automatically mean a model is best for every use case. Consider precision, recall, class balance, and the cost of errors.")

# ---------------------------------------------------------
# ROC AND CONFUSION MATRIX
# ---------------------------------------------------------
elif page == "ROC Curve & Confusion Matrix":
    st.title("ROC Curve & Confusion Matrix")
    st.subheader("ROC curve comparison")
    fig, ax = plt.subplots(figsize=(9, 6))
    for name, model in models.items():
        probabilities = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, probabilities)
        auc_value = roc_auc_score(y_test, probabilities)
        ax.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {auc_value:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1, label="Random baseline")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title("ROC Curve Comparison — Poverty Dataset")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.25)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.subheader("Confusion matrices")
    selected = st.selectbox("Select model", list(models.keys()))
    matrix = model_details[selected]["matrix"]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Predicted Low", "Predicted High"],
                yticklabels=["Actual Low", "Actual High"], ax=ax)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_title(f"{selected} — Confusion Matrix")
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    tn, fp, fn, tp = matrix.ravel()
    a, b, c, d = st.columns(4)
    a.metric("True Negative", int(tn))
    b.metric("False Positive", int(fp))
    c.metric("False Negative", int(fn))
    d.metric("True Positive", int(tp))
    st.subheader("Classification report")
    st.dataframe(pd.DataFrame(model_details[selected]["report"]).T, use_container_width=True)

# ---------------------------------------------------------
# DATASET
# ---------------------------------------------------------
elif page == "Dataset":
    st.title("Dataset Explorer")
    st.write(f"Current data source: **{source_label}**")
    st.caption(f"{len(df):,} rows × {len(df.columns):,} columns")
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.subheader("Missing values by column")
    missing_values = df.isna().sum().rename("Missing values").to_frame()
    st.dataframe(missing_values, use_container_width=True)
    st.download_button(
        "Download loaded dataset as CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="poverty_dataset.csv",
        mime="text/csv"
    )

st.sidebar.divider()
st.sidebar.caption("Poverty Analytics & Prediction System | Built with Streamlit")
