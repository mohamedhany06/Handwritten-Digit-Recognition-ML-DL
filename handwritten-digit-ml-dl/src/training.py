from pathlib import Path
import copy
import json
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, random_split
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.base import clone
from .models import build_classical_models, DigitMLP
from .evaluation import save_evaluation

def train_classical_models(X_train, y_train, X_test, y_test, output_dir):
    results = {}
    fitted = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for name, model in build_classical_models().items():
        scores = cross_val_score(clone(model), X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        metrics = save_evaluation(name, y_test, predictions, output_dir)
        metrics["cv_accuracy_mean"] = float(np.mean(scores))
        metrics["cv_accuracy_std"] = float(np.std(scores))
        results[name] = metrics
        fitted[name] = model
    return results, fitted

def train_neural_network(X_train, y_train, X_test, y_test, output_dir,
                          epochs=60, batch_size=64, patience=8, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X = torch.tensor(X_train, dtype=torch.float32)
    y = torch.tensor(y_train, dtype=torch.long)
    dataset = TensorDataset(X, y)
    val_size = max(1, int(0.15 * len(dataset)))
    train_size = len(dataset) - val_size
    generator = torch.Generator().manual_seed(seed)
    train_ds, val_ds = random_split(dataset, [train_size, val_size], generator=generator)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    model = DigitMLP().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    history = {"train_loss": [], "val_loss": [], "train_accuracy": [], "val_accuracy": []}

    for _ in range(epochs):
        model.train()
        train_loss_sum, train_correct, train_total = 0.0, 0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item() * len(yb)
            train_correct += (logits.argmax(1) == yb).sum().item()
            train_total += len(yb)

        model.eval()
        val_loss_sum, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                loss = criterion(logits, yb)
                val_loss_sum += loss.item() * len(yb)
                val_correct += (logits.argmax(1) == yb).sum().item()
                val_total += len(yb)

        train_loss = train_loss_sum / train_total
        val_loss = val_loss_sum / val_total
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_accuracy"].append(train_correct / train_total)
        history["val_accuracy"].append(val_correct / val_total)

        if val_loss < best_loss:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X_test, dtype=torch.float32).to(device))
        predictions = logits.argmax(1).cpu().numpy()

    metrics = save_evaluation("PyTorch MLP", y_test, predictions, output_dir)
    metrics["epochs_trained"] = len(history["train_loss"])
    metrics["device"] = str(device)
    torch.save(model.cpu().state_dict(), Path(output_dir) / "pytorch_mlp_state_dict.pth")

    with open(Path(output_dir) / "neural_network_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history["train_loss"], label="Train")
    axes[0].plot(history["val_loss"], label="Validation")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[1].plot(history["train_accuracy"], label="Train")
    axes[1].plot(history["val_accuracy"], label="Validation")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(Path(output_dir) / "neural_network_learning_curves.png", dpi=140)
    plt.close(fig)
    return metrics, model
