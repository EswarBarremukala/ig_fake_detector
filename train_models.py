"""
Train SVM and KNN models on the Instagram fake account dataset.
Run:  python train_models.py
Outputs: models/svm_model.pkl, models/knn_model.pkl, models/scaler.pkl, models/report.json
"""
import pandas as pd
import numpy as np
import pickle, json, os
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, roc_auc_score)

FEATURES = [
    "followers", "following", "post_count", "follower_ratio",
    "avg_likes", "avg_comments", "engagement_rate", "account_age_days",
    "username_suspicion_score",
    "has_biography", "has_profile_pic", "has_full_name",
    "has_external_url", "is_private", "is_verified"
]

def train():
    csv = os.path.join(os.path.dirname(__file__), "dataset", "instagram_accounts.csv")
    df  = pd.read_csv(csv)

    X = df[FEATURES].values
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    # ── SVM ──────────────────────────────────────────────────────────────────
    print("Training SVM …")
    svm_params = {"C": [0.1, 1, 10, 100], "gamma": ["scale", "auto"], "kernel": ["rbf", "linear"]}
    svm_grid   = GridSearchCV(SVC(probability=True, random_state=42),
                              svm_params, cv=5, scoring="f1", n_jobs=-1)
    svm_grid.fit(X_train, y_train)
    svm_model  = svm_grid.best_estimator_
    svm_pred   = svm_model.predict(X_test)
    svm_prob   = svm_model.predict_proba(X_test)[:, 1]
    svm_acc    = accuracy_score(y_test, svm_pred)
    svm_auc    = roc_auc_score(y_test, svm_prob)
    svm_cv     = cross_val_score(svm_model, X_train, y_train, cv=5, scoring="accuracy").mean()
    svm_report = classification_report(y_test, svm_pred, output_dict=True)
    svm_cm     = confusion_matrix(y_test, svm_pred).tolist()
    print(f"  Best params : {svm_grid.best_params_}")
    print(f"  Test acc    : {svm_acc:.4f}")
    print(f"  ROC-AUC     : {svm_auc:.4f}")
    print(f"  CV acc (5)  : {svm_cv:.4f}")

    # ── KNN ──────────────────────────────────────────────────────────────────
    print("Training KNN …")
    knn_params = {"n_neighbors": [3, 5, 7, 9, 11, 15], "weights": ["uniform", "distance"],
                  "metric": ["euclidean", "manhattan"]}
    knn_grid   = GridSearchCV(KNeighborsClassifier(),
                              knn_params, cv=5, scoring="f1", n_jobs=-1)
    knn_grid.fit(X_train, y_train)
    knn_model  = knn_grid.best_estimator_
    knn_pred   = knn_model.predict(X_test)
    knn_prob   = knn_model.predict_proba(X_test)[:, 1]
    knn_acc    = accuracy_score(y_test, knn_pred)
    knn_auc    = roc_auc_score(y_test, knn_prob)
    knn_cv     = cross_val_score(knn_model, X_train, y_train, cv=5, scoring="accuracy").mean()
    knn_report = classification_report(y_test, knn_pred, output_dict=True)
    knn_cm     = confusion_matrix(y_test, knn_pred).tolist()
    print(f"  Best params : {knn_grid.best_params_}")
    print(f"  Test acc    : {knn_acc:.4f}")
    print(f"  ROC-AUC     : {knn_auc:.4f}")
    print(f"  CV acc (5)  : {knn_cv:.4f}")

    # ── Save ──────────────────────────────────────────────────────────────────
    os.makedirs("models", exist_ok=True)
    with open("models/svm_model.pkl", "wb") as f: pickle.dump(svm_model, f)
    with open("models/knn_model.pkl", "wb") as f: pickle.dump(knn_model, f)
    with open("models/scaler.pkl",    "wb") as f: pickle.dump(scaler, f)

    report = {
        "svm": {
            "accuracy": round(svm_acc, 4),
            "roc_auc" : round(svm_auc, 4),
            "cv_accuracy": round(svm_cv, 4),
            "best_params": svm_grid.best_params_,
            "confusion_matrix": svm_cm,
            "classification_report": svm_report
        },
        "knn": {
            "accuracy": round(knn_acc, 4),
            "roc_auc" : round(knn_auc, 4),
            "cv_accuracy": round(knn_cv, 4),
            "best_params": knn_grid.best_params_,
            "confusion_matrix": knn_cm,
            "classification_report": knn_report
        },
        "features": FEATURES,
        "dataset_size": len(df),
        "train_size": len(X_train),
        "test_size": len(X_test)
    }
    with open("models/report.json", "w") as f:
        json.dump(report, f, indent=2)

    print("\nAll models saved to models/")
    return report

if __name__ == "__main__":
    train()
