import numpy as np
from src.data import load_and_prepare_data
from src.models import build_classical_models, DigitMLP

def test_data_split_shapes_and_labels():
    data = load_and_prepare_data()
    assert data.X_train.shape[1] == 64
    assert data.X_test.shape[1] == 64
    assert set(np.unique(data.y_train)) == set(range(10))
    assert set(np.unique(data.y_test)) == set(range(10))
    assert data.X_train_scaled.shape == data.X_train.shape

def test_classical_model_factory():
    models = build_classical_models()
    assert set(models) == {"Logistic Regression", "SVM (RBF)", "Random Forest"}

def test_pytorch_model_output_shape():
    import torch
    model = DigitMLP()
    output = model(torch.zeros(4, 64))
    assert tuple(output.shape) == (4, 10)
