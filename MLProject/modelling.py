"""MLflow Project training entry point for GitHub Actions CI (Kriteria 3)."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from urllib.parse import unquote, urlparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

TARGET_COL = "Churn"


def artifact_uri_to_path(uri: str) -> str:
    """Convert file:// URI to local filesystem path if applicable."""
    parsed = urlparse(uri)
    if parsed.scheme == "file":
        return unquote(parsed.path)
    return uri


def parse_args() -> argparse.Namespace:
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Train Telco Churn model via MLflow Project.")
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--max-depth", type=int, default=8)
    parser.add_argument("--min-samples-split", type=int, default=5)
    parser.add_argument("--min-samples-leaf", type=int, default=2)
    parser.add_argument(
        "--dataset",
        type=str,
        default=str(base_dir / "telco_churn_preprocessing" / "train_processed.csv"),
    )
    parser.add_argument(
        "--test-dataset",
        type=str,
        default=str(base_dir / "telco_churn_preprocessing" / "test_processed.csv"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    train_path = Path(args.dataset)
    test_path = Path(args.test_dataset)
    if not train_path.exists():
        train_path = Path(__file__).resolve().parent / args.dataset
    if not test_path.exists():
        test_path = Path(__file__).resolve().parent / args.test_dataset

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    X_train = train_df.drop(columns=[TARGET_COL])
    y_train = train_df[TARGET_COL]
    X_test = test_df.drop(columns=[TARGET_COL])
    y_test = test_df[TARGET_COL]

    max_depth = None if args.max_depth <= 0 else args.max_depth

    # Reuse active run started by `mlflow run` if present, otherwise start a new run
    active_run = mlflow.active_run()
    context = mlflow.start_run(run_id=active_run.info.run_id) if active_run else mlflow.start_run(run_name="ci_rf_model")

    with context as run:
        model = RandomForestClassifier(
            n_estimators=args.n_estimators,
            max_depth=max_depth,
            min_samples_split=args.min_samples_split,
            min_samples_leaf=args.min_samples_leaf,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, y_proba)),
            "log_loss": float(log_loss(y_test, y_proba)),
        }

        mlflow.log_params(
            {
                "n_estimators": args.n_estimators,
                "max_depth": max_depth,
                "min_samples_split": args.min_samples_split,
                "min_samples_leaf": args.min_samples_leaf,
                "class_weight": "balanced",
                "random_state": 42,
            }
        )
        mlflow.log_metrics(metrics)

        signature = infer_signature(X_train, model.predict(X_train))
        input_example = X_train.iloc[:5]
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            input_example=input_example,
            signature=signature,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)

            # Confusion matrix
            cm_file = tmp_path / "training_confusion_matrix.png"
            fig, ax = plt.subplots(figsize=(6, 5))
            ConfusionMatrixDisplay.from_predictions(
                y_test, y_pred, display_labels=["No Churn", "Churn"], cmap="Blues", ax=ax
            )
            ax.set_title("CI Confusion Matrix (Test Set)")
            fig.tight_layout()
            fig.savefig(cm_file, dpi=150)
            plt.close(fig)
            mlflow.log_artifact(str(cm_file))

            # ROC curve
            roc_file = tmp_path / "roc_curve.png"
            fig, ax = plt.subplots(figsize=(6, 5))
            RocCurveDisplay.from_predictions(y_test, y_proba, ax=ax, name="CI RandomForest")
            ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
            ax.set_title("CI ROC Curve (Test Set)")
            fig.tight_layout()
            fig.savefig(roc_file, dpi=150)
            plt.close(fig)
            mlflow.log_artifact(str(roc_file))

            # metric_info.json
            metric_file = tmp_path / "metric_info.json"
            metric_file.write_text(
                json.dumps({"run_id": run.info.run_id, "metrics": metrics}, indent=2),
                encoding="utf-8",
            )
            mlflow.log_artifact(str(metric_file))

            # classification_report.txt
            report_file = tmp_path / "classification_report.txt"
            report_file.write_text(
                classification_report(
                    y_test, y_pred, target_names=["No Churn", "Churn"], digits=4
                ),
                encoding="utf-8",
            )
            mlflow.log_artifact(str(report_file))

        # Write run metadata so GitHub Actions can reliably locate run_id and artifacts
        meta_out = os.getenv("CI_RUN_INFO_PATH")
        if meta_out:
            meta_path = Path(meta_out)
            meta_path.parent.mkdir(parents=True, exist_ok=True)
            meta_path.write_text(
                json.dumps(
                    {
                        "run_id": run.info.run_id,
                        "experiment_id": run.info.experiment_id,
                        "artifact_uri": run.info.artifact_uri,
                        "artifact_dir": artifact_uri_to_path(run.info.artifact_uri),
                        "metrics": metrics,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

        print(f"RUN_ID={run.info.run_id}")
        print(f"METRICS={json.dumps(metrics)}")


if __name__ == "__main__":
    main()
