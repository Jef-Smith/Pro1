"""
Example script to create and train three classification models for ensemble testing
Uses sample data from sklearn
"""

import joblib
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, accuracy_score
import numpy as np

def train_example_models():
    """Train three different models on iris dataset"""

    # Load data
    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("Training three classification models...\n")

    # Model 1: Random Forest
    print("1. Training Random Forest Classifier...")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train_scaled, y_train)
    rf_pred = rf_model.predict(X_test_scaled)
    rf_acc = accuracy_score(y_test, rf_pred)
    print(f"   Accuracy: {rf_acc:.4f}\n")
    joblib.dump(rf_model, 'model_1_random_forest.pkl')

    # Model 2: SVM
    print("2. Training Support Vector Machine...")
    svm_model = SVC(kernel='rbf', random_state=42)
    svm_model.fit(X_train_scaled, y_train)
    svm_pred = svm_model.predict(X_test_scaled)
    svm_acc = accuracy_score(y_test, svm_pred)
    print(f"   Accuracy: {svm_acc:.4f}\n")
    joblib.dump(svm_model, 'model_2_svm.pkl')

    # Model 3: KNN
    print("3. Training K-Nearest Neighbors...")
    knn_model = KNeighborsClassifier(n_neighbors=5)
    knn_model.fit(X_train_scaled, y_train)
    knn_pred = knn_model.predict(X_test_scaled)
    knn_acc = accuracy_score(y_test, knn_pred)
    print(f"   Accuracy: {knn_acc:.4f}\n")
    joblib.dump(knn_model, 'model_3_knn.pkl')

    # Ensemble voting
    print("=" * 50)
    print("Ensemble Voting Results:")
    print("=" * 50)
    votes = np.column_stack([rf_pred, svm_pred, knn_pred])
    ensemble_pred = np.array([np.bincount(vote).argmax() for vote in votes])
    ensemble_acc = accuracy_score(y_test, ensemble_pred)
    print(f"Ensemble Accuracy: {ensemble_acc:.4f}\n")

    print("\nModels saved:")
    print("  - model_1_random_forest.pkl")
    print("  - model_2_svm.pkl")
    print("  - model_3_knn.pkl")

    return rf_acc, svm_acc, knn_acc, ensemble_acc


if __name__ == "__main__":
    train_example_models()
