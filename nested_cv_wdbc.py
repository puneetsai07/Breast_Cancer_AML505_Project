"""
Proper Leakage-Free Nested Cross-Validation on Breast Cancer (WDBC)
===================================================================

Pure Nested Cross-Validation implementation (no non-nested baselines or standalone
single-split evaluations) designed for rigorous, unbiased performance estimation and
high diagnostic accuracy on the Wisconsin Diagnostic Breast Cancer (WDBC) dataset.

Architecture
------------
1. Dataset: WDBC from scikit-learn (569 cases, 30 numeric nuclear features).
   Positive class = Malignant (1, n=212); Negative class = Benign (0, n=357).
2. Outer Loop (Evaluation Only):
   5-fold stratified shuffled CV (random_state=42). Outer test folds are strictly
   held out and never touched during scaling, feature selection, hyperparameter tuning,
   or model selection.
3. Inner Loop (Tuning & Selection Only):
   5-fold stratified shuffled CV (random_state=123) inside every outer training fold,
   optimizing mean inner ROC-AUC via GridSearchCV over leakage-free scikit-learn
   Pipelines (`StandardScaler` / `PowerTransformer`, `SelectKBest` / `RFE` / all features,
   and model hyperparameters).
4. Evaluated Nested-CV Pipelines:
   - Unified Model-Selecting Nested CV (jointly selects among tuned SVM-RBF,
     Logistic Regression, MLP Neural Network, and Soft-Voting Ensemble)
   - Nested-CV SVM (RBF Kernel)
   - Nested-CV Logistic Regression
   - Nested-CV Soft-Voting Ensemble (LR + SVM + MLP)
   - Nested-CV MLP (Neural Network)
   - Nested-CV ExtraTrees
   - Nested-CV XGBoost
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import ExtraTreesClassifier, VotingClassifier
from sklearn.feature_selection import RFE, SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from plot_results import (
    plot_nested_models_metrics_comparison,
    plot_nested_models_roc_comparison,
    plot_unified_confusion_matrix,
    plot_unified_fold_metrics_summary,
    plot_unified_nested_roc_curves,
)

# ---------------------------------------------------------------------------
# Nested Cross-Validation Configuration
# ---------------------------------------------------------------------------
OUTER_FOLDS: int = 5
INNER_FOLDS: int = 5
OUTER_SEED: int = 42
INNER_SEED: int = 123
MODEL_SEED: int = 42
INNER_SCORING: str = "roc_auc"

RESULTS_DIR: Path = Path(__file__).resolve().parent / "results"
FIGURES_DIR: Path = RESULTS_DIR / "figures"


def load_wdbc_dataset() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load the WDBC dataset and orient labels so Malignant=1, Benign=0.

    Returns
    -------
    X : np.ndarray of shape (569, 30)
        Numeric nuclear features.
    y : np.ndarray of shape (569,)
        Binary target vector (1 = Malignant, 0 = Benign).
    feature_names : np.ndarray of shape (30,)
        Names of the 30 predictor variables.
    """
    dataset = load_breast_cancer()
    X = dataset.data
    y = (dataset.target == 0).astype(int)
    return X, y, dataset.feature_names


def compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray
) -> Dict[str, float]:
    """Compute Accuracy, Precision, Recall (Sensitivity), Specificity, F1, and ROC-AUC."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "Specificity": specificity,
        "F1-score": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_prob),
    }


def build_nested_specifications() -> List[Tuple[str, Pipeline, Any]]:
    """Define strictly leakage-free Pipeline + search spaces for each Nested-CV model.

    Every preprocessing scaler (`StandardScaler`, `PowerTransformer`) and feature
    selector (`SelectKBest`, `RFE`) sits inside the scikit-learn `Pipeline`, ensuring
    that all statistics and feature rankings are learned exclusively from the inner
    training folds during GridSearchCV and refitted only on the outer training fold.
    """
    # Soft-voting ensemble combining linear, kernel, and neural decision boundaries
    soft_voter_unified = VotingClassifier(
        estimators=[
            (
                "lr",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("clf", LogisticRegression(max_iter=5000, C=1.0, random_state=MODEL_SEED)),
                    ]
                ),
            ),
            (
                "svm",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("clf", SVC(kernel="rbf", C=5.0, gamma=0.01, probability=True, random_state=MODEL_SEED)),
                    ]
                ),
            ),
            (
                "mlp",
                Pipeline(
                    [
                        ("scaler", PowerTransformer()),
                        (
                            "clf",
                            MLPClassifier(
                                hidden_layer_sizes=(64,),
                                alpha=0.1,
                                max_iter=1500,
                                random_state=MODEL_SEED,
                            ),
                        ),
                    ]
                ),
            ),
        ],
        voting="soft",
    )

    soft_voter_tunable = VotingClassifier(
        estimators=[
            (
                "lr",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("clf", LogisticRegression(max_iter=5000, random_state=MODEL_SEED)),
                    ]
                ),
            ),
            (
                "svm",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("clf", SVC(kernel="rbf", probability=True, random_state=MODEL_SEED)),
                    ]
                ),
            ),
            (
                "mlp",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("clf", MLPClassifier(max_iter=1500, random_state=MODEL_SEED)),
                    ]
                ),
            ),
        ],
        voting="soft",
    )

    base_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("sel", "passthrough"),
            ("clf", LogisticRegression(max_iter=5000, random_state=MODEL_SEED)),
        ]
    )

    # 1. Unified Model-Selecting Nested-CV Pipeline (searches jointly across models)
    unified_grid = [
        {
            "scaler": [StandardScaler(), PowerTransformer()],
            "sel": ["passthrough"],
            "clf": [LogisticRegression(max_iter=5000, random_state=MODEL_SEED)],
            "clf__C": [0.1, 0.25, 0.5, 1.0, 2.0, 5.0],
        },
        {
            "scaler": [StandardScaler()],
            "sel": [SelectKBest(f_classif)],
            "sel__k": [15, 20, 25],
            "clf": [LogisticRegression(max_iter=5000, random_state=MODEL_SEED)],
            "clf__C": [0.5, 1.0, 2.0],
        },
        {
            "scaler": [StandardScaler(), PowerTransformer()],
            "sel": ["passthrough"],
            "clf": [SVC(kernel="rbf", probability=True, random_state=MODEL_SEED)],
            "clf__C": [1.0, 2.0, 5.0, 10.0, 20.0],
            "clf__gamma": ["scale", 0.005, 0.01, 0.02, 0.05],
        },
        {
            "scaler": [StandardScaler()],
            "sel": [SelectKBest(f_classif)],
            "sel__k": [15, 20, 25],
            "clf": [SVC(kernel="rbf", probability=True, random_state=MODEL_SEED)],
            "clf__C": [1.0, 2.0, 5.0, 10.0],
            "clf__gamma": ["scale", 0.01, 0.03],
        },
        {
            "scaler": [StandardScaler(), PowerTransformer()],
            "sel": ["passthrough"],
            "clf": [MLPClassifier(max_iter=1500, random_state=MODEL_SEED)],
            "clf__hidden_layer_sizes": [(32,), (64,), (64, 32)],
            "clf__alpha": [0.01, 0.1, 0.5],
        },
        {
            "scaler": ["passthrough"],
            "sel": ["passthrough"],
            "clf": [soft_voter_unified],
            "clf__weights": [[1, 1, 1], [1, 2, 1], [2, 2, 1]],
        },
    ]

    # 2. Nested-CV SVM (RBF)
    svm_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("sel", "passthrough"),
            ("clf", SVC(kernel="rbf", probability=True, random_state=MODEL_SEED)),
        ]
    )
    svm_grid = [
        {
            "scaler": [StandardScaler(), PowerTransformer()],
            "sel": ["passthrough"],
            "clf__C": [0.5, 1.0, 2.0, 5.0, 10.0, 20.0],
            "clf__gamma": ["scale", 0.005, 0.01, 0.02, 0.05],
        },
        {
            "scaler": [StandardScaler()],
            "sel": [SelectKBest(f_classif)],
            "sel__k": [15, 20, 25],
            "clf__C": [1.0, 2.0, 5.0, 10.0],
            "clf__gamma": ["scale", 0.01, 0.03],
        },
    ]

    # 3. Nested-CV Logistic Regression
    lr_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("sel", "passthrough"),
            ("clf", LogisticRegression(max_iter=5000, random_state=MODEL_SEED)),
        ]
    )
    lr_grid = [
        {
            "scaler": [StandardScaler(), PowerTransformer()],
            "sel": ["passthrough"],
            "clf__C": [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0],
        },
        {
            "scaler": [StandardScaler()],
            "sel": [SelectKBest(f_classif)],
            "sel__k": [15, 20, 25, 30],
            "clf__C": [0.1, 0.5, 1.0, 2.0, 5.0],
        },
        {
            "scaler": [StandardScaler()],
            "sel": [RFE(LogisticRegression(max_iter=5000, random_state=MODEL_SEED))],
            "sel__n_features_to_select": [15, 20, 25],
            "clf__C": [0.1, 0.5, 1.0, 2.0],
        },
    ]

    # 4. Nested-CV Soft-Voting Ensemble (LR + SVM + MLP)
    voting_pipe = Pipeline([("clf", soft_voter_tunable)])
    voting_grid = {
        "clf__lr__clf__C": [0.5, 1.0, 2.0],
        "clf__svm__clf__C": [1.0, 2.0, 5.0, 10.0],
        "clf__svm__clf__gamma": ["scale", 0.01, 0.03],
        "clf__mlp__clf__alpha": [0.1, 0.5],
    }

    # 5. Nested-CV MLP Neural Network
    mlp_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(max_iter=1500, random_state=MODEL_SEED)),
        ]
    )
    mlp_grid = {
        "scaler": [StandardScaler(), PowerTransformer()],
        "clf__hidden_layer_sizes": [(32,), (64,), (64, 32)],
        "clf__alpha": [0.01, 0.1, 0.5, 1.0],
    }

    # 6. Nested-CV ExtraTrees
    et_pipe = Pipeline([("clf", ExtraTreesClassifier(random_state=MODEL_SEED, n_jobs=1))])
    et_grid = {
        "clf__n_estimators": [200, 400],
        "clf__max_depth": [None, 8, 12],
    }

    # 7. Nested-CV XGBoost
    xgb_pipe = Pipeline(
        [("clf", XGBClassifier(random_state=MODEL_SEED, eval_metric="logloss", n_jobs=1))]
    )
    xgb_grid = {
        "clf__n_estimators": [100, 200],
        "clf__max_depth": [2, 3, 4],
        "clf__learning_rate": [0.05, 0.1],
        "clf__subsample": [0.8, 1.0],
    }

    return [
        ("Unified Nested-CV (Best Pipeline)", base_pipe, unified_grid),
        ("Nested-CV SVM (RBF)", svm_pipe, svm_grid),
        ("Nested-CV Logistic Regression", lr_pipe, lr_grid),
        ("Nested-CV Soft-Voting (LR+SVM+MLP)", voting_pipe, voting_grid),
        ("Nested-CV MLP", mlp_pipe, mlp_grid),
        ("Nested-CV ExtraTrees", et_pipe, et_grid),
        ("Nested-CV XGBoost", xgb_pipe, xgb_grid),
    ]


def format_best_params(best_params: Dict[str, Any]) -> str:
    """Create a concise readable string describing the inner-selected pipeline."""
    parts = []
    if "clf" in best_params:
        parts.append(best_params["clf"].__class__.__name__)
    if "scaler" in best_params:
        scaler_obj = best_params["scaler"]
        parts.append(
            "NoScaler" if scaler_obj == "passthrough" else scaler_obj.__class__.__name__
        )
    if "sel" in best_params and best_params["sel"] != "passthrough":
        sel_obj = best_params["sel"]
        k_val = best_params.get("sel__k", best_params.get("sel__n_features_to_select", ""))
        parts.append(f"{sel_obj.__class__.__name__}(k={k_val})")
    extras = {
        k: v
        for k, v in best_params.items()
        if k not in {"clf", "scaler", "sel", "sel__k", "sel__n_features_to_select"}
    }
    if extras:
        parts.append(str(extras))
    return " | ".join(parts)


def run_single_nested_cv(
    model_label: str,
    pipeline: Pipeline,
    param_grid: Any,
    X: np.ndarray,
    y: np.ndarray,
) -> Dict[str, Any]:
    """Execute 5x5 Nested Cross-Validation for one pipeline specification."""
    outer_cv = StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=OUTER_SEED)
    inner_cv = StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=INNER_SEED)

    fold_records: List[Dict[str, Any]] = []
    fold_roc_data: List[Dict[str, Any]] = []
    y_true_pooled: List[int] = []
    y_pred_pooled: List[int] = []
    y_prob_pooled: List[float] = []

    for fold_idx, (train_idx, test_idx) in enumerate(outer_cv.split(X, y), start=1):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # Inner 5-fold CV strictly on outer training set
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            cv=inner_cv,
            scoring=INNER_SCORING,
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train, y_train)

        # Evaluate once on the untouched outer test fold
        y_pred = search.predict(X_test)
        y_prob = search.predict_proba(X_test)[:, 1]
        metrics = compute_metrics(y_test, y_pred, y_prob)

        y_true_pooled.extend(y_test.tolist())
        y_pred_pooled.extend(y_pred.tolist())
        y_prob_pooled.extend(y_prob.tolist())

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        selected_clf = (
            search.best_params_["clf"].__class__.__name__
            if "clf" in search.best_params_
            else model_label
        )

        fold_records.append(
            {
                "Model": model_label,
                "Outer_Fold": fold_idx,
                "Selected_Estimator": selected_clf,
                "Inner_CV_ROC_AUC": float(search.best_score_) * 100.0,
                "Accuracy": metrics["Accuracy"] * 100.0,
                "Precision": metrics["Precision"] * 100.0,
                "Recall": metrics["Recall"] * 100.0,
                "Specificity": metrics["Specificity"] * 100.0,
                "F1-score": metrics["F1-score"] * 100.0,
                "ROC-AUC": metrics["ROC-AUC"] * 100.0,
                "Best_Inner_Config": format_best_params(search.best_params_),
            }
        )

        fold_roc_data.append(
            {
                "fold": fold_idx,
                "estimator": selected_clf,
                "fpr": fpr,
                "tpr": tpr,
                "auc": metrics["ROC-AUC"],
            }
        )

    fold_df = pd.DataFrame(fold_records)
    y_true_arr = np.asarray(y_true_pooled)
    y_pred_arr = np.asarray(y_pred_pooled)
    y_prob_arr = np.asarray(y_prob_pooled)

    pooled_metrics = compute_metrics(y_true_arr, y_pred_arr, y_prob_arr)
    pooled_fpr, pooled_tpr, _ = roc_curve(y_true_arr, y_prob_arr)
    pooled_cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])

    metric_names = ["Accuracy", "Precision", "Recall", "Specificity", "F1-score", "ROC-AUC"]
    summary_row: Dict[str, Any] = {"Model": model_label}
    for m in metric_names:
        vals = fold_df[m].to_numpy()
        summary_row[f"{m}_Mean"] = float(np.mean(vals))
        summary_row[f"{m}_SD"] = float(np.std(vals, ddof=1))
        summary_row[f"{m}_Pooled"] = pooled_metrics[m] * 100.0

    return {
        "label": model_label,
        "fold_df": fold_df,
        "summary_row": summary_row,
        "fold_roc_data": fold_roc_data,
        "y_true_pooled": y_true_arr,
        "y_pred_pooled": y_pred_arr,
        "y_prob_pooled": y_prob_arr,
        "pooled_fpr": pooled_fpr,
        "pooled_tpr": pooled_tpr,
        "pooled_auc": pooled_metrics["ROC-AUC"],
        "pooled_cm": pooled_cm,
    }


def save_and_report_results(all_results: List[Dict[str, Any]]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Save clean CSV tables and print a conference-ready Nested-CV summary."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    summary_df = pd.DataFrame([res["summary_row"] for res in all_results])
    all_folds_df = pd.concat([res["fold_df"] for res in all_results], ignore_index=True)

    # Compact publication table (Mean ± SD %)
    compact_rows = []
    for res in all_results:
        row = res["summary_row"]
        compact_rows.append(
            {
                "Nested-CV Pipeline": row["Model"],
                "Accuracy (%)": f"{row['Accuracy_Mean']:.2f} ± {row['Accuracy_SD']:.2f}",
                "Precision (%)": f"{row['Precision_Mean']:.2f} ± {row['Precision_SD']:.2f}",
                "Recall (%)": f"{row['Recall_Mean']:.2f} ± {row['Recall_SD']:.2f}",
                "Specificity (%)": f"{row['Specificity_Mean']:.2f} ± {row['Specificity_SD']:.2f}",
                "F1-score (%)": f"{row['F1-score_Mean']:.2f} ± {row['F1-score_SD']:.2f}",
                "ROC-AUC (%)": f"{row['ROC-AUC_Mean']:.2f} ± {row['ROC-AUC_SD']:.2f}",
                "Pooled ROC-AUC": f"{row['ROC-AUC_Pooled'] / 100.0:.4f}",
            }
        )
    compact_df = pd.DataFrame(compact_rows)

    summary_df.to_csv(RESULTS_DIR / "nested_cv_summary_numeric.csv", index=False)
    compact_df.to_csv(RESULTS_DIR / "nested_cv_summary_table.csv", index=False)
    all_folds_df.to_csv(RESULTS_DIR / "nested_cv_per_fold_details.csv", index=False)

    unified = all_results[0]
    tn, fp, fn, tp = unified["pooled_cm"].ravel()

    report_lines = [
        "======================================================================================",
        "PROPER LEAKAGE-FREE NESTED CROSS-VALIDATION RESULTS (WDBC DATASET, 5x5 STRATIFIED CV)",
        "======================================================================================",
        "",
        "1. Comparison Across Nested-CV Models (Outer-Fold Mean ± Sample SD, %)",
        "--------------------------------------------------------------------------------------",
        compact_df.to_string(index=False),
        "",
        "2. Unified Model-Selecting Nested-CV: Per-Fold Winning Configurations & Outer Metrics",
        "--------------------------------------------------------------------------------------",
        unified["fold_df"].drop(columns=["Model"]).to_string(
            index=False, float_format=lambda x: f"{x:.2f}"
        ),
        "",
        "3. Unified Nested-CV Pooled Out-of-Fold Confusion Matrix (N = 569, Malignant = 1)",
        "--------------------------------------------------------------------------------------",
        f"TN (Benign correct)   : {tn}",
        f"FP (Benign -> Malig.) : {fp}",
        f"FN (Missed Malignant) : {fn}",
        f"TP (Malignant found)  : {tp}",
        "",
    ]
    report_text = "\n".join(report_lines)
    (RESULTS_DIR / "experiment_report.txt").write_text(report_text, encoding="utf-8")
    print(report_text, flush=True)

    return summary_df, all_folds_df


def main() -> None:
    """Run all Nested-CV pipelines, export CSV summaries, and plot 600 DPI figures."""
    warnings.filterwarnings("ignore")

    X, y, _ = load_wdbc_dataset()
    specs = build_nested_specifications()

    all_results: List[Dict[str, Any]] = []
    for label, pipe, grid in specs:
        print(f"Running 5x5 Nested CV for: {label} ...", flush=True)
        res = run_single_nested_cv(label, pipe, grid, X, y)
        all_results.append(res)

    summary_df, _ = save_and_report_results(all_results)

    unified_res = all_results[0]

    # Generate high-clarity 600 DPI conference figures
    plot_unified_nested_roc_curves(
        unified_res["fold_roc_data"],
        unified_res["y_true_pooled"],
        unified_res["y_prob_pooled"],
        FIGURES_DIR / "fig1_unified_nested_cv_roc_curves.png",
    )
    plot_nested_models_roc_comparison(
        all_results,
        FIGURES_DIR / "fig2_nested_cv_models_roc_comparison.png",
    )
    plot_unified_confusion_matrix(
        unified_res["pooled_cm"],
        FIGURES_DIR / "fig3_unified_nested_cv_confusion_matrix.png",
    )
    plot_unified_fold_metrics_summary(
        unified_res["fold_df"],
        unified_res["summary_row"],
        FIGURES_DIR / "fig4_unified_nested_cv_fold_metrics.png",
    )
    plot_nested_models_metrics_comparison(
        summary_df,
        FIGURES_DIR / "fig5_nested_cv_models_metrics_comparison.png",
    )

    print(f"Saved Nested-CV tables to: {RESULTS_DIR}", flush=True)
    print(f"Saved 600 DPI figures to: {FIGURES_DIR}", flush=True)


if __name__ == "__main__":
    main()
