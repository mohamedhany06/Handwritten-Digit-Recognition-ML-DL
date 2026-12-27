from pathlib import Path
import json
import joblib
import pandas as pd
from src.data import load_and_prepare_data
from src.training import train_classical_models, train_neural_network

def main():
    output_dir = Path("artifacts")
    output_dir.mkdir(exist_ok=True)
    data = load_and_prepare_data()

    classical_results, fitted_models = train_classical_models(
        data.X_train_scaled, data.y_train, data.X_test_scaled, data.y_test, output_dir
    )
    for name, model in fitted_models.items():
        filename = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        joblib.dump(model, output_dir / f"{filename}.joblib")

    nn_metrics, _ = train_neural_network(
        data.X_train_scaled, data.y_train, data.X_test_scaled, data.y_test, output_dir
    )
    all_results = dict(classical_results)
    all_results["PyTorch MLP"] = nn_metrics

    summary = pd.DataFrame([
        {
            "model": name,
            "accuracy": values["accuracy"],
            "weighted_precision": values["weighted_precision"],
            "weighted_recall": values["weighted_recall"],
            "weighted_f1": values["weighted_f1"],
            "cv_accuracy_mean": values.get("cv_accuracy_mean"),
            "cv_accuracy_std": values.get("cv_accuracy_std"),
        }
        for name, values in all_results.items()
    ]).sort_values("weighted_f1", ascending=False)
    summary.to_csv(output_dir / "model_comparison.csv", index=False)
    with open(output_dir / "all_metrics.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    joblib.dump(data.scaler, output_dir / "standard_scaler.joblib")
    print("\nModel comparison (held-out test set):")
    print(summary.to_string(index=False))
    print(f"\nArtifacts saved to: {output_dir.resolve()}")

if __name__ == "__main__":
    main()
