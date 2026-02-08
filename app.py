import streamlit as st
import numpy as np
import pandas as pd
import joblib
import plotly.graph_objects as go

from sklearn.metrics import (
    classification_report,
    roc_curve,
    auc,
    accuracy_score
)
from sklearn.model_selection import train_test_split

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="Breast Cancer MLP Dashboard",
    layout="wide"
)

st.title("🧠 Breast Cancer Detection using MLP")
st.write("Manual MLP | K-Fold Cross Validation | Streamlit Dashboard")

# -----------------------------
# Load Saved Artifacts
# -----------------------------
model = joblib.load("model/mlp_manual_model.pkl")
scaler = joblib.load("model/scaler.pkl")
cv_scores = np.load("model/cv_scores.npy")

data = pd.read_csv("data/breast_cancer_cleaned.csv")

# -----------------------------
# Prepare Data (IMPORTANT FIX)
# -----------------------------
# ❌ Remove ID – never use it for ML
if "id" in data.columns:
    data = data.drop(columns=["id"])

X = data.drop("diagnosis", axis=1)
y = data["diagnosis"]

# ✅ Now scaler will match
X_scaled = scaler.transform(X)

# -----------------------------
# Manual MLP Functions
# -----------------------------
def forward_propagate(network, row):
    inputs = row
    for layer in network:
        new_inputs = []
        for neuron in layer:
            activation = neuron['weights'][-1]
            for i in range(len(neuron['weights']) - 1):
                activation += neuron['weights'][i] * inputs[i]
            output = 1 / (1 + np.exp(-activation))
            neuron['output'] = output
            new_inputs.append(output)
        inputs = new_inputs
    return inputs

def predict(network, row):
    outputs = forward_propagate(network, row)
    return outputs.index(max(outputs))

def predict_proba(network, row):
    outputs = forward_propagate(network, row)
    return outputs[1]  # probability of Malignant

# -----------------------------
# Tabs
# -----------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "🔍 Prediction",
    "📊 Model Performance",
    "📈 ROC Curve",
    "📦 Download Report"
])

# =====================================================
# TAB 1: Prediction
# =====================================================
with tab1:
    st.subheader("Patient Feature Input")

    # Important features for manual input
    important_features = [
        "radius_mean",
        "texture_mean",
        "perimeter_mean",
        "area_mean",
        "smoothness_mean"
    ]

    user_values = {}

    for col in important_features:
        user_values[col] = st.slider(
            col,
            float(X[col].min()),
            float(X[col].max()),
            float(X[col].mean())
        )

    # Fill remaining features with dataset mean
    final_input = []
    for col in X.columns:
        if col in user_values:
            final_input.append(user_values[col])
        else:
            final_input.append(X[col].mean())

    input_scaled = scaler.transform([final_input])
    prediction = predict(model, list(input_scaled[0]) + [0])

    if prediction == 1:
        st.error("⚠️ Malignant (Cancer Detected)")
    else:
        st.success("✅ Benign (No Cancer Detected)")


# =====================================================
# TAB 2: Model Performance
# =====================================================
with tab2:
    st.subheader("📊 Cross-Validation Accuracy")

    cv_df = pd.DataFrame({
        "Fold": range(1, len(cv_scores) + 1),
        "Accuracy": cv_scores
    })

    st.bar_chart(cv_df.set_index("Fold"))
    st.write("**Mean CV Accuracy:**", round(np.mean(cv_scores), 4))

    st.subheader("🧪 Train vs Test Accuracy")

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    y_train_pred = [predict(model, list(x) + [0]) for x in X_train]
    y_test_pred = [predict(model, list(x) + [0]) for x in X_test]

    acc_df = pd.DataFrame({
        "Dataset": ["Train", "Test"],
        "Accuracy": [
            accuracy_score(y_train, y_train_pred),
            accuracy_score(y_test, y_test_pred)
        ]
    })

    st.bar_chart(acc_df.set_index("Dataset"))

# =====================================================
# TAB 3: ROC Curve
# =====================================================
with tab3:
    st.subheader("📈 ROC Curve")

    y_probs = [
        predict_proba(model, list(x) + [0])
        for x in X_scaled
    ]

    fpr, tpr, _ = roc_curve(y, y_probs)
    roc_auc = auc(fpr, tpr)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=fpr, y=tpr,
        name=f"AUC = {roc_auc:.2f}",
        mode="lines"
    ))

    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode="lines",
        line=dict(dash="dash"),
        name="Random Guess"
    ))

    fig.update_layout(
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate"
    )

    st.plotly_chart(fig, use_container_width=True)


# =====================================================
# TAB 4: Download Report
# =====================================================
with tab4:
    st.subheader("📦 Classification Report")

    y_pred = [predict(model, list(x) + [0]) for x in X_scaled]
    report = classification_report(y, y_pred, output_dict=True)

    report_df = pd.DataFrame(report).transpose()
    st.dataframe(report_df)

    st.download_button(
        "⬇️ Download Report (CSV)",
        report_df.to_csv().encode("utf-8"),
        "classification_report.csv",
        "text/csv"
    )
