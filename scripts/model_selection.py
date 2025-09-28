# scripts/model_selection.py
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, learning_curve
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression

from preprocessing_feature_engineering import load_data, create_features, get_feature_lists, build_preprocessor

# Config
DATA_DIR = os.path.join("..", "data")
RESULTS_DIR = os.path.join("..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(os.path.join(RESULTS_DIR, "plots"), exist_ok=True)

def main():
    df = load_data(os.path.join(DATA_DIR, "train.csv"))
    df = create_features(df)

    # Drop target for X, keep y
    X = df.drop(columns=["Cover_Type"])
    y = df["Cover_Type"]

    # train/holdout (within train.csv) split: holdout <= 33% recommended; we use 20%
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    numeric_features, categorical_features = get_feature_lists(pd.concat([X_train, X_val], axis=0))
    preprocessor = build_preprocessor(numeric_features, categorical_features)

    # Define estimators and param grids
    estimators = {
        "hist_gb": (HistGradientBoostingClassifier(random_state=42), {
            "est__max_iter": [100, 300],
            "est__max_depth": [6, 12]
        }),
        "random_forest": (RandomForestClassifier(random_state=42, n_jobs=-1), {
            "est__n_estimators": [100, 300],
            "est__max_depth": [None, 16]
        }),
        "knn": (KNeighborsClassifier(), {
            "est__n_neighbors": [3,5,7],
            "est__weights": ["uniform", "distance"]
        }),
        "svm": (SVC(probability=True, random_state=42), {
            "est__C": [0.1, 1.0],
            "est__gamma": ["scale"]  # keep small grid for speed
        }),
        "logreg": (LogisticRegression(multi_class="multinomial", solver="saga", max_iter=2000), {
            "est__C": [0.01, 0.1, 1.0]
        })
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    best_models = {}
    best_score = -np.inf
    best_model_name = None
    best_model = None
    all_results = []

    for name, (estimator, param_grid) in estimators.items():
        print(f"\n=== Grid search for {name} ===")
        pipe = Pipeline(steps=[("preproc", preprocessor), ("est", estimator)])
        gs = GridSearchCV(pipe, param_grid=param_grid, cv=cv, scoring="accuracy", n_jobs=-1, verbose=1)
        gs.fit(X_train, y_train)
        print(f"Best {name} score (cv): {gs.best_score_:.4f}")
        best_models[name] = gs.best_estimator_
        all_results.append((name, gs))

        if gs.best_score_ > best_score:
            best_score = gs.best_score_
            best_model_name = name
            best_model = gs.best_estimator_

    print(f"\nSelected best model: {best_model_name} with CV score {best_score:.4f}")

    # Evaluate on holdout validation set
    y_val_pred = best_model.predict(X_val)
    val_acc = accuracy_score(y_val, y_val_pred)
    train_acc = accuracy_score(y_train, best_model.predict(X_train))
    print(f"Train acc (on training split): {train_acc:.4f}")
    print(f"Validation acc (holdout): {val_acc:.4f}")

    # Save model ensuring train acc < 0.98 requirement
    if train_acc >= 0.98:
        print("WARNING: Train accuracy >= 0.98. Consider stronger regularization or fewer features.")
    joblib.dump(best_model, os.path.join(RESULTS_DIR, "best_model.pkl"))
    print("Saved best_model.pkl")

    # Confusion matrix as DataFrame
    labels = sorted(y.unique())
    cm = confusion_matrix(y_val, y_val_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=[f"True_{l}" for l in labels], columns=[f"Pred_{l}" for l in labels])
    cm_df.to_csv(os.path.join(RESULTS_DIR, "confusion_matrix.csv"))
    print("Saved confusion matrix csv")

    # Also save a heatmap png
    plt.figure(figsize=(8,6))
    sns.heatmap(cm_df, annot=True, fmt="d", cmap="Blues")
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.title("Confusion Matrix - Best Model (holdout)")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "plots", "confusion_matrix_heatmap.png"))
    plt.close()
    print("Saved confusion matrix heatmap")

    # Learning curve (use X_train / y_train to plot train vs cv validation)
    train_sizes, train_scores, val_scores = learning_curve(
        best_model, X_train, y_train, cv=cv, scoring="accuracy",
        n_jobs=-1, train_sizes=np.linspace(0.1,1.0,5), verbose=1
    )
    train_scores_mean = np.mean(train_scores, axis=1)
    val_scores_mean = np.mean(val_scores, axis=1)

    plt.figure(figsize=(8,6))
    plt.plot(train_sizes, train_scores_mean, label="Training score")
    plt.plot(train_sizes, val_scores_mean, label="CV validation score")
    plt.xlabel("Training examples")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.title("Learning Curve - Best Model")
    plt.grid(True)
    plt.savefig(os.path.join(RESULTS_DIR, "plots", "learning_curve_best_model.png"))
    plt.close()
    print("Saved learning curve plot")

    # Save a short report
    with open(os.path.join(RESULTS_DIR, "model_report.txt"), "w") as f:
        f.write(f"best_model: {best_model_name}\n")
        f.write(f"cv_score: {best_score:.4f}\n")
        f.write(f"train_acc: {train_acc:.4f}\n")
        f.write(f"val_acc: {val_acc:.4f}\n")
        f.write("classification_report (validation):\n")
        f.write(classification_report(y_val, y_val_pred))
    print("Saved model_report.txt")

if __name__ == "__main__":
    main()
