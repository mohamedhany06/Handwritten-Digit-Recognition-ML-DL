from pathlib import Path
import joblib
import numpy as np
import streamlit as st
import torch
from sklearn.datasets import load_digits
from src.data import load_and_prepare_data
from src.models import DigitMLP

st.set_page_config(page_title="Digit Recognition Lab", page_icon="🔢", layout="wide")
st.title("Handwritten Digit Recognition")
st.caption("Compare classical Machine Learning models with a PyTorch Neural Network.")

ARTIFACTS = Path("artifacts")
required = [
    ARTIFACTS / "standard_scaler.joblib",
    ARTIFACTS / "logistic_regression.joblib",
    ARTIFACTS / "svm_rbf.joblib",
    ARTIFACTS / "random_forest.joblib",
    ARTIFACTS / "pytorch_mlp_state_dict.pth",
]
if not all(p.exists() for p in required):
    st.warning("Trained artifacts are missing. Run `python train.py` first.")
    st.stop()

@st.cache_resource
def load_models():
    scaler = joblib.load(ARTIFACTS / "standard_scaler.joblib")
    models = {
        "Logistic Regression": joblib.load(ARTIFACTS / "logistic_regression.joblib"),
        "SVM (RBF)": joblib.load(ARTIFACTS / "svm_rbf.joblib"),
        "Random Forest": joblib.load(ARTIFACTS / "random_forest.joblib"),
    }
    nn = DigitMLP()
    nn.load_state_dict(torch.load(ARTIFACTS / "pytorch_mlp_state_dict.pth", map_location="cpu", weights_only=True))
    nn.eval()
    return scaler, models, nn

scaler, models, nn = load_models()
data = load_and_prepare_data()
digits = load_digits()
index = st.slider("Choose a test example", 0, len(data.X_test) - 1, 0)
raw = data.X_test[index].reshape(1, -1)
scaled = scaler.transform(raw)
actual = int(data.y_test[index])

left, right = st.columns([1, 2])
with left:
    st.subheader("Input image")
    st.image(data.X_test_images[index], width=220, clamp=True)
    st.metric("Actual digit", actual)

predictions = {}
for name, model in models.items():
    predictions[name] = int(model.predict(scaled)[0])
with torch.no_grad():
    predictions["PyTorch MLP"] = int(nn(torch.tensor(scaled, dtype=torch.float32)).argmax(1).item())

with right:
    st.subheader("Model predictions")
    cols = st.columns(4)
    for col, (name, pred) in zip(cols, predictions.items()):
        with col:
            st.metric(name, pred, "Correct" if pred == actual else "Incorrect")
    st.dataframe(
        [{"Model": name, "Prediction": pred, "Correct": pred == actual}
         for name, pred in predictions.items()],
        use_container_width=True,
        hide_index=True
    )

st.info("This demo uses held-out examples from the built-in 8×8 Digits dataset. It is a learning and benchmarking project, not a general handwriting OCR product.")
