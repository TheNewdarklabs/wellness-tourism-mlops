# Step 3 of the pipeline: tune, compare and evaluate models, track everything
# in MLflow, and save the winner where the workflow will commit it.
#
# Approach
#   * three tree-based candidates: Random Forest, Gradient Boosting, XGBoost
#   * each one tuned with RandomizedSearchCV (5-fold, scored on F1 because only
#     ~19% of customers buy, so accuracy alone would look good while missing buyers)
#   * every parameter combination tried is logged as its own MLflow run
#   * the winner is chosen on cross-validated F1 (the test set is only used once,
#     for the final report)
#   * the 0/1 cut-off is tuned on out-of-fold training predictions instead of
#     assuming 0.5
import json
import os
import time

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     cross_val_predict)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

SPLIT_DIR = os.path.join("tourism_project", "data", "processed")
DEPLOY_DIR = os.path.join("tourism_project", "deployment")
MODEL_FILE = os.path.join(DEPLOY_DIR, "wellness_model.joblib")
CARD_FILE = os.path.join(DEPLOY_DIR, "model_card.json")
TARGET = "ProdTaken"
SEED = 7
N_ITER = 12

CATEGORICAL = ["TypeofContact", "Occupation", "Gender", "ProductPitched", "MaritalStatus"]
NUMERIC = [
    "Age", "CityTier", "DurationOfPitch", "NumberOfPersonVisiting",
    "NumberOfFollowups", "PreferredPropertyStar", "NumberOfTrips", "Passport",
    "PitchSatisfactionScore", "OwnCar", "NumberOfChildrenVisiting", "MonthlyIncome",
]


def build_preprocessor():
    # Tree models do not need scaling, so numbers pass through after imputation.
    # Imputers are there for future data drops; the current file has no gaps.
    cat_steps = Pipeline([
        ("fill", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUMERIC),
        ("cat", cat_steps, CATEGORICAL),
    ])


def candidates(pos_weight):
    return {
        "random_forest": (
            RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=1),
            {
                "clf__n_estimators": [200, 300, 400],
                "clf__max_depth": [None, 8, 12, 16],
                "clf__min_samples_leaf": [1, 2, 4],
                "clf__max_features": ["sqrt", 0.5],
            },
        ),
        "gradient_boosting": (
            GradientBoostingClassifier(random_state=SEED),
            {
                "clf__n_estimators": [150, 250, 350],
                "clf__learning_rate": [0.05, 0.1, 0.2],
                "clf__max_depth": [3, 4, 5],
                "clf__subsample": [0.8, 1.0],
            },
        ),
        "xgboost": (
            XGBClassifier(scale_pos_weight=pos_weight, eval_metric="logloss",
                          tree_method="hist", device="cpu",
                          random_state=SEED, n_jobs=1),
            {
                "clf__n_estimators": [200, 300, 500],
                "clf__max_depth": [3, 5, 7],
                "clf__learning_rate": [0.03, 0.08, 0.15],
                "clf__subsample": [0.8, 1.0],
                "clf__colsample_bytree": [0.7, 1.0],
            },
        ),
    }


def best_threshold(y_true, proba):
    grid = np.round(np.arange(0.20, 0.81, 0.01), 2)
    scores = [f1_score(y_true, (proba >= t).astype(int)) for t in grid]
    i = int(np.argmax(scores))
    return float(grid[i]), float(scores[i])


def scores_at(y_true, proba, threshold):
    pred = (proba >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
        "roc_auc": roc_auc_score(y_true, proba),
    }


def main():
    train = pd.read_csv(os.path.join(SPLIT_DIR, "train.csv"))
    test = pd.read_csv(os.path.join(SPLIT_DIR, "test.csv"))
    features = NUMERIC + CATEGORICAL
    X_train, y_train = train[features], train[TARGET]
    X_test, y_test = test[features], test[TARGET]

    pos_weight = round((y_train == 0).sum() / (y_train == 1).sum(), 3)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # The workflow points this at the MLflow server it starts; in Colab it
    # falls back to a local ./mlruns folder.
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("wellness-package-purchase")
    print(f"[train] MLflow tracking at {tracking_uri}")
    print(f"[train] train rows {len(train)}, test rows {len(test)}, "
          f"negative/positive ratio {pos_weight}")

    results = {}
    with mlflow.start_run(run_name="model-selection") as parent:
        mlflow.log_params({"cv_folds": 5, "search_iterations": N_ITER,
                           "selection_metric": "f1", "seed": SEED,
                           "train_rows": len(train), "test_rows": len(test)})

        for name, (estimator, grid) in candidates(pos_weight).items():
            t0 = time.time()
            pipe = Pipeline([("prep", build_preprocessor()), ("clf", estimator)])
            search = RandomizedSearchCV(
                pipe, grid, n_iter=N_ITER, scoring="f1", cv=cv,
                random_state=SEED, n_jobs=-1, return_train_score=True,
                error_score="raise",
            )
            search.fit(X_train, y_train)

            with mlflow.start_run(run_name=name, nested=True):
                cvr = pd.DataFrame(search.cv_results_)
                # one child run per parameter combination that was tried
                for _, row in cvr.iterrows():
                    with mlflow.start_run(run_name=f"{name}-trial", nested=True):
                        mlflow.log_params({k.replace("clf__", ""): v
                                           for k, v in row["params"].items()})
                        mlflow.log_metrics({
                            "cv_f1_mean": row["mean_test_score"],
                            "cv_f1_std": row["std_test_score"],
                            "train_f1_mean": row["mean_train_score"],
                        })
                best_params = {k.replace("clf__", ""): v
                               for k, v in search.best_params_.items()}
                mlflow.log_params(best_params)
                mlflow.log_metric("best_cv_f1", search.best_score_)
                cvr.to_csv(f"cv_results_{name}.csv", index=False)
                mlflow.log_artifact(f"cv_results_{name}.csv")
                os.remove(f"cv_results_{name}.csv")

            results[name] = search
            print(f"[train] {name:<18} best CV F1 {search.best_score_:.4f} "
                  f"({time.time() - t0:.0f}s) params {best_params}")

        winner_name = max(results, key=lambda n: results[n].best_score_)
        winner = results[winner_name]
        print(f"[train] selected model: {winner_name}")

        # cut-off chosen from out-of-fold probabilities on the training data
        oof = cross_val_predict(clone(winner.best_estimator_), X_train, y_train,
                                cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
        threshold, oof_f1 = best_threshold(y_train, oof)
        print(f"[train] tuned threshold {threshold:.2f} (out-of-fold F1 {oof_f1:.4f})")

        model = winner.best_estimator_
        train_scores = scores_at(y_train, model.predict_proba(X_train)[:, 1], threshold)
        test_proba = model.predict_proba(X_test)[:, 1]
        test_scores = scores_at(y_test, test_proba, threshold)
        test_pred = (test_proba >= threshold).astype(int)

        mlflow.log_params({"selected_model": winner_name, "threshold": threshold})
        mlflow.log_metrics({f"train_{k}": v for k, v in train_scores.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_scores.items()})
        mlflow.log_metric("oof_f1", oof_f1)

        print("\n[train] train vs test at the tuned threshold")
        print(pd.DataFrame({"train": train_scores, "test": test_scores}).round(4).to_string())
        print("\n[train] test classification report")
        print(classification_report(y_test, test_pred, digits=3))
        cm = confusion_matrix(y_test, test_pred)
        print("[train] test confusion matrix (rows = actual, cols = predicted)")
        print(pd.DataFrame(cm, index=["actual 0", "actual 1"],
                           columns=["pred 0", "pred 1"]).to_string())

        # feature importance from the fitted tree model
        names = model.named_steps["prep"].get_feature_names_out()
        names = [n.split("__", 1)[1] for n in names]
        imp = pd.Series(model.named_steps["clf"].feature_importances_, index=names)
        top = imp.sort_values(ascending=False).head(10)
        print("\n[train] top 10 features")
        print(top.round(4).to_string())

        # save the model bundle for the app
        os.makedirs(DEPLOY_DIR, exist_ok=True)
        bundle = {
            "pipeline": model,
            "threshold": threshold,
            "features": features,
            "model_name": winner_name,
        }
        joblib.dump(bundle, MODEL_FILE)

        card = {
            "model": winner_name,
            "params": {k.replace("clf__", ""): v for k, v in winner.best_params_.items()},
            "threshold": threshold,
            "cv_f1": round(float(winner.best_score_), 4),
            "test_metrics": {k: round(float(v), 4) for k, v in test_scores.items()},
            "trained_at_utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime()),
            "mlflow_run_id": parent.info.run_id,
        }
        with open(CARD_FILE, "w") as fh:
            json.dump(card, fh, indent=2, default=str)
        mlflow.log_artifact(MODEL_FILE)
        mlflow.log_artifact(CARD_FILE)
        print(f"\n[train] saved {MODEL_FILE} and {CARD_FILE}")

    # short summary on the GitHub Actions run page
    summary_file = os.getenv("GITHUB_STEP_SUMMARY")
    if summary_file:
        with open(summary_file, "a") as fh:
            fh.write("## Model training result\n\n")
            fh.write("| candidate | best CV F1 |\n|---|---|\n")
            for n, s in results.items():
                fh.write(f"| {n} | {s.best_score_:.4f} |\n")
            fh.write(f"\nSelected **{winner_name}**, threshold {threshold:.2f}\n\n")
            fh.write("| test metric | value |\n|---|---|\n")
            for k, v in test_scores.items():
                fh.write(f"| {k} | {v:.4f} |\n")


if __name__ == "__main__":
    main()
