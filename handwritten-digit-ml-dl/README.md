# Handwritten Digit Recognition: Machine Learning vs Deep Learning

A reproducible Python project that compares classical Machine Learning models with a PyTorch Neural Network on the built-in scikit-learn Digits dataset.

## Project goals
- Build a complete ML workflow: loading, preprocessing, stratified splitting, scaling, training, cross-validation, and evaluation.
- Compare Logistic Regression, Support Vector Machine (RBF), and Random Forest.
- Build and train a Multi-Layer Perceptron (MLP) using PyTorch.
- Evaluate models using accuracy, precision, recall, F1-score, confusion matrices, and training curves.
- Save trained models and provide a small Streamlit demo.

## Dataset
The project uses `sklearn.datasets.load_digits`, a built-in dataset of 1,797 grayscale images. Each image is 8×8 pixels and represents one digit from 0 to 9. Pixel intensities range from 0 to 16.

No manual download or Kaggle account is required.

## Repository structure
```text
handwritten-digit-ml-dl/
├── app.py
├── train.py
├── requirements.txt
├── README.md
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── models.py
│   ├── training.py
│   └── evaluation.py
├── tests/
│   └── test_pipeline.py
└── artifacts/                 # generated after training
```

## Setup
Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

For a CPU-only PyTorch installation, follow the official selector at https://pytorch.org/get-started/locally/ if the default install is unsuitable for your machine.

## Train and evaluate
Run from the repository root:

```bash
python train.py
```

The script:
1. Loads the Digits dataset.
2. Creates stratified train/test partitions.
3. Standardizes features for the classical models and neural network.
4. Trains three scikit-learn models.
5. Runs stratified cross-validation on the training partition.
6. Trains a PyTorch MLP with a validation split and early stopping.
7. Evaluates all models on the held-out test set.
8. Saves metrics, fitted models, and plots under `artifacts/`.

## Run the demo
After training:

```bash
streamlit run app.py
```

The app lets you select a held-out test example and compare predictions from the trained models.

## Run tests
```bash
python -m pytest
```

## Evaluation and interpretation
Do not judge a model by accuracy alone. Review the classification report and confusion matrix to identify which digits are confused most often. Cross-validation scores are computed on the training partition; the final test partition is kept separate for final evaluation.

The dataset is small and consists of 8×8 images. Results should not be interpreted as proof of performance on arbitrary real-world handwriting or camera images.

## Reproducibility
Random seeds are fixed in the training pipeline. Exact scores can still vary slightly across library versions and hardware backends.

## Suggested CV description (use only after you have run and reviewed the project)
**Handwritten Digit Recognition – ML vs Deep Learning | Python, Scikit-learn, PyTorch**
- Developed an end-to-end image classification pipeline on the scikit-learn Digits dataset, including preprocessing, stratified splitting, and model evaluation.
- Benchmarked Logistic Regression, SVM, and Random Forest against a PyTorch MLP using cross-validation and held-out test metrics.
- Generated classification reports, confusion matrices, and learning curves; packaged trained models in an interactive Streamlit demo.

## Author
Mohamed Hany
