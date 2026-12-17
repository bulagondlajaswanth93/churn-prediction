"""Customer churn prediction: data cleaning, model comparison and export.

Run:  python train.py
Outputs: model/churn_model.joblib, model/metrics.json, model/feature_importance.csv
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path("data/Telco-Customer-Churn.csv")
MODEL_DIR = Path("model")
RANDOM_STATE = 42


def load_and_clean(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    # Data quality checks
    print(f"Rows: {len(df)}, duplicate customer IDs: {df['customerID'].duplicated().sum()}")

    # TotalCharges is stored as text; blanks (new customers with tenure 0) become NaN
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    print(f"Missing TotalCharges after conversion: {df['TotalCharges'].isna().sum()}")

    df = df.drop(columns=["customerID"])
    df["Churn"] = (df["Churn"] == "Yes").astype(int)
    print(f"Churn rate: {df['Churn'].mean():.1%}")
    return df


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = X.select_dtypes(exclude="number").columns.tolist()
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])


def evaluate(model, X_test, y_test) -> dict:
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "precision": round(precision_score(y_test, pred), 4),
        "recall": round(recall_score(y_test, pred), 4),
        "f1": round(f1_score(y_test, pred), 4),
        "roc_auc": round(roc_auc_score(y_test, proba), 4),
    }


def main() -> None:
    df = load_and_clean(DATA_PATH)
    X, y = df.drop(columns=["Churn"]), df["Churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    # class_weight="balanced" because only ~27% of customers churn
    candidates = {
        "Logistic Regression": (
            LogisticRegression(max_iter=1000, class_weight="balanced"),
            {"clf__C": [0.1, 1, 10]}),
        "Random Forest": (
            RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
            {"clf__n_estimators": [200, 400], "clf__max_depth": [6, 10, None],
             "clf__min_samples_leaf": [1, 5]}),
    }

    results, fitted = {}, {}
    for name, (clf, grid) in candidates.items():
        pipe = Pipeline([("prep", build_preprocessor(X)), ("clf", clf)])
        search = GridSearchCV(pipe, grid, cv=5, scoring="roc_auc", n_jobs=-1)
        search.fit(X_train, y_train)
        results[name] = {**evaluate(search.best_estimator_, X_test, y_test),
                         "cv_roc_auc": round(float(search.best_score_), 4),
                         "best_params": search.best_params_}
        fitted[name] = search.best_estimator_
        print(f"\n{name}: {results[name]}")

    best_name = max(results, key=lambda n: results[n]["roc_auc"])
    best_model = fitted[best_name]
    print(f"\nBest model by test ROC-AUC: {best_name}")

    # Permutation importance on the raw columns (easy to explain to business users)
    imp = permutation_importance(best_model, X_test, y_test, scoring="roc_auc",
                                 n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1)
    importance = (pd.DataFrame({"feature": X.columns, "importance": imp.importances_mean})
                  .sort_values("importance", ascending=False))
    print("\nTop drivers of churn:\n", importance.head(8).to_string(index=False))

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(best_model, MODEL_DIR / "churn_model.joblib")
    importance.to_csv(MODEL_DIR / "feature_importance.csv", index=False)
    with open(MODEL_DIR / "metrics.json", "w") as f:
        json.dump({"best_model": best_name, "results": results,
                   "churn_rate": round(float(y.mean()), 4)}, f, indent=2)


if __name__ == "__main__":
    main()
