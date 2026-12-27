import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

def build_classical_models(random_state: int = 42):
    return {
        "Logistic Regression": LogisticRegression(max_iter=3000, solver="lbfgs"),
        "SVM (RBF)": SVC(kernel="rbf", C=5.0, gamma="scale"),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=None, random_state=random_state,
            n_jobs=-1, class_weight=None
        ),
    }

class DigitMLP(nn.Module):
    """A compact fully connected neural network for 8x8 digit vectors."""
    def __init__(self, input_dim: int = 64, num_classes: int = 10):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.network(x)
