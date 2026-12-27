from dataclasses import dataclass
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

@dataclass
class DatasetBundle:
    X_train: object
    X_test: object
    y_train: object
    y_test: object
    X_train_scaled: object
    X_test_scaled: object
    scaler: StandardScaler
    X_test_images: object

def load_and_prepare_data(test_size: float = 0.20, random_state: int = 42) -> DatasetBundle:
    """Load 8x8 digit images and create a reproducible stratified split."""
    digits = load_digits()
    X = digits.data
    y = digits.target
    X_train, X_test, y_train, y_test, _, X_test_images = train_test_split(
        X, y, digits.images, test_size=test_size, random_state=random_state, stratify=y
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return DatasetBundle(
        X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test,
        X_train_scaled=X_train_scaled, X_test_scaled=X_test_scaled,
        scaler=scaler, X_test_images=X_test_images
    )
