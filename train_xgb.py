# USE XGBOOST

import argparse
import json
import os

import joblib
import pandas as pd
# training the model
from sklearn.feature_extraction.text import TfidfVectorizer
# --- MODIFIED: Import XGBoost ---
from xgboost import XGBClassifier
# ------------------------------
from sklearn.metrics import (
    accuracy_score, classification_report, f1_score, roc_curve, roc_auc_score, auc
)
import matplotlib
matplotlib.use("Agg")  # headless, non-interactive backend for saving figures
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder # <<< IMPORT LabelEncoder
# pipeline
from sklearn.pipeline import Pipeline
# code carbon
from codecarbon.emissions_tracker import EmissionsTracker
from typing import Union

# NEW: shap/numpy for explanations
import numpy as np
import shap
import traceback # Import traceback for error details
import gc # Import gc for garbage collection


# ----------------------------------------------------------------------------------------------------------------- #


def load_data(path: str) -> pd.DataFrame:
    """
    Loads and cleans the dataset from a CSV file.
    """
    df = pd.read_csv(path, encoding="utf-8", engine="python", on_bad_lines="skip")
    # Standardize column names used below
    col_map = {c.lower(): c for c in df.columns}
    text_col = col_map.get("statement", col_map.get("text", None))
    label_col = col_map.get("status", col_map.get("label", None))
    if text_col is None or label_col is None:
        raise ValueError(
            f"Expected a text column ('statement' or 'text') and a label column ('status' or 'label'). Found: {list(df.columns)}"
        )
    df = df.rename(columns={text_col: "text", label_col: "label"})
    # Drop unnamed index columns if present
    for c in list(df.columns):
        if c.lower().startswith("unnamed"):
            df = df.drop(columns=[c])
    # Clean
    df = df.dropna(subset=["text", "label"]).drop_duplicates(subset=["text", "label"])
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(str)
    return df


# --- MODIFIED: Build pipeline with XGBoost ---
def build_pipeline() -> Pipeline:
    """
    Constructs the Scikit-learn pipeline with TF-IDF and an XGBoost classifier.
    """
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=3,
                    max_df=0.95,
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
            ),
            (
                "clf",
                XGBClassifier(
                    n_estimators=300,
                    learning_rate=0.1,
                    max_depth=6,
                    objective='multi:softprob',
                    eval_metric='mlogloss',
                    use_label_encoder=False, # Set to False
                    n_jobs=-1,
                    random_state=42,
                    # Note: Handle class imbalance manually if needed (e.g., sample weights)
                ),
            ),
        ]
    )
# ----------------------------------------


def main():
    """
    Main function to run the data loading, training, and evaluation pipeline.
    """
    parser = argparse.ArgumentParser(description="Train MindCue text classifier with XGBoost")
    parser.add_argument("--data_path", default="Combined Data.csv",
                        help="CSV with columns: statement/text, status/label")
    parser.add_argument("--model_out", default="models/mindcue_textclf_xgb.joblib")
    parser.add_argument("--labels_out", default="models/labels.json")
    parser.add_argument("--metrics_out", default="static/performance_metrics_xgb.json",
                        help="Path to save model performance metrics JSON.")
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--random_state", type=int, default=42)
    parser.add_argument("--subsample", type=int, default=0, help="Optional: train on N rows (stratified). 0 = full")
    parser.add_argument("--shap_out", default="reports/shap_xgb", help="Directory to save SHAP plots")
    args = parser.parse_args()

    tracker = EmissionsTracker(output_dir="reports/", project_name="mindcue_training_xgb")

    try:
        tracker.start()

        os.makedirs(os.path.dirname(args.model_out), exist_ok=True)
        os.makedirs(args.shap_out, exist_ok=True)
        os.makedirs(os.path.dirname(args.metrics_out), exist_ok=True)

        print("Loading data...")
        df = load_data(args.data_path)

        if args.subsample and args.subsample > 0 and args.subsample < len(df):
            print(f"Subsampling to {args.subsample} rows...")
            df = df.groupby("label", group_keys=False).apply(lambda x: x.sample(
                frac=min(1.0, args.subsample / len(df)), random_state=args.random_state
            ))
            df = df.sample(frac=1, random_state=args.random_state).reset_index(drop=True)

        X = df["text"].values
        y_str = df["label"].values # <<< Keep original string labels

        # --- Encode string labels to integers --- # <<< ADDED BLOCK
        le = LabelEncoder()
        y = le.fit_transform(y_str) # y is now numpy array of integers (0, 1, 2...)
        # --- End Encoding Block ---

        # --- Save labels ---
        unique_labels = le.classes_.tolist() # Get ordered labels from encoder
        os.makedirs(os.path.dirname(args.labels_out), exist_ok=True)
        with open(args.labels_out, "w", encoding="utf-8") as f:
            json.dump(unique_labels, f, ensure_ascii=False, indent=4)
        print(f"Saved label list to {args.labels_out}")
        # -------------------

        # Split data (y is now integer labels)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=args.test_size, random_state=args.random_state, stratify=y
        )
        # Keep string versions of y_test for reporting if needed
        _, _, _, y_test_str = train_test_split(
            X, y_str, test_size=args.test_size, random_state=args.random_state, stratify=y_str
        )

        print("Building and training the XGBoost pipeline...")
        pipe = build_pipeline()
        pipe.fit(X_train, y_train) # Fit with integer labels

        print(f"Saving model to {args.model_out}...")
        joblib.dump(pipe, args.model_out, compress=3)
        print("Model saved.")

        # Evaluate
        print("Evaluating model performance...")
        y_pred = pipe.predict(X_test) # Predicts integer labels
        try:
            acc = accuracy_score(y_test, y_pred) # Use integer labels
            macro_f1 = f1_score(y_test, y_pred, average="macro") # Use integer labels
            # Use string labels (unique_labels) for target_names in report
            report = classification_report(y_test, y_pred, digits=3, target_names=unique_labels)
            print(f"\nAccuracy: {acc:.4f}\nMacro F1: {macro_f1:.4f}")
            print("\nClassification Report:\n", report)
            metrics = {
                "accuracy": acc,
                "macro_f1_score": macro_f1,
                "classification_report": report
            }

            # ROC curve and AUC
            try:
                y_pred_proba = pipe.predict_proba(X_test)
                plt.figure(figsize=(8, 6))
                for i, class_label_str in enumerate(unique_labels): # <<< CORRECTED LOOP
                    # Binarize y_test based on the current integer index 'i'
                    y_test_binarized = (y_test == i).astype(int)
                    # roc_curve uses binarized y_test
                    fpr, tpr, _ = roc_curve(y_test_binarized, y_pred_proba[:, i])
                    roc_auc = auc(fpr, tpr)
                    # Use the string label for the plot legend
                    plt.plot(fpr, tpr, lw=2, label=f'ROC {class_label_str} (area = {roc_auc:.2f})')
                # <<< END CORRECTED LOOP

                plt.plot([0, 1], [0, 1], color='darkblue', lw=2, linestyle='--')
                plt.xlim([0.0, 1.0])
                plt.ylim([0.0, 1.05])
                plt.xlabel('False Positive Rate')
                plt.ylabel('True Positive Rate')
                plt.title('Receiver Operating Characteristic (ROC) - OvR (XGBoost)')
                plt.legend(loc="lower right")
                plt.tight_layout()
                roc_filename = "roc_curve_xgb.png"
                plt.savefig(os.path.join(args.shap_out, roc_filename), dpi=200, bbox_inches="tight")
                plt.close()
                metrics["roc_auc_ovr_plot"] = roc_filename

            except Exception as e:
                print(f"Could not generate ROC plot: {e}")
                traceback.print_exc()

            with open(args.metrics_out, "w", encoding="utf-8") as f:
                json.dump(metrics, f, ensure_ascii=False, indent=4)
            print(f"Saved performance metrics to {args.metrics_out}")

        except Exception as e:
            print(f"Evaluation failed: {e}")
            traceback.print_exc()

        # --- SHAP block for Tree models (Loop through ALL classes) ---
        try:
            print("Computing SHAP explanations for ALL classes (XGBoost Tree Explainer)...")
            vectorizer = pipe.named_steps["tfidf"]
            clf = pipe.named_steps["clf"]

            X_test_tfidf  = vectorizer.transform(X_test)
            feature_names = vectorizer.get_feature_names_out()
            # classes_ are now integers 0, 1, 2... from the classifier if accessed directly
            # We will use unique_labels (string names) for filenames and print statements

            sample_rows = int(min(64, X_test_tfidf.shape[0]))
            X_test_dense_sample = X_test_tfidf[:sample_rows].toarray()

            explainer = shap.Explainer(clf, feature_names=feature_names)
            shap_values = explainer(X_test_dense_sample)

            # Loop through integer index and string label name
            for class_idx, class_name_str in enumerate(unique_labels): # <<< Use unique_labels (strings) here
                print(f"--- Generating SHAP plots for class: {class_name_str} ---") # Use string name for printing

                # 1) Global bar
                try:
                    # shap_values[:, :, class_idx] accesses the explanations for the i-th class
                    shap.plots.bar(shap_values[:, :, class_idx], max_display=25, show=False)
                    fig = plt.gcf()
                    fig.tight_layout()
                    # Use string name for filename
                    fig.savefig(os.path.join(args.shap_out, f"shap_bar_global_{class_name_str}.png"),
                                dpi=220, bbox_inches="tight")
                    plt.close(fig); gc.collect()
                except Exception as e:
                    print(f"Failed to generate global bar plot for {class_name_str}: {e}")
                    plt.close('all'); gc.collect()

                # 2) Local waterfall
                try:
                    row_idx = 0
                    # Check base_values structure - adjust access if needed
                    base_val_row = shap_values.base_values[row_idx]
                    if isinstance(base_val_row, (np.ndarray, list)) and len(base_val_row) == len(unique_labels):
                        base_val_row_class = base_val_row[class_idx]
                    else: # Fallback if base_values is single or structure mismatch
                        base_val_row_class = base_val_row[0] if isinstance(base_val_row, (np.ndarray, list)) else base_val_row


                    exp_row_class = shap.Explanation(
                        values=shap_values.values[row_idx, :, class_idx],
                        base_values=base_val_row_class,
                        data=shap_values.data[row_idx],
                        feature_names=feature_names
                    )
                    shap.plots.waterfall(exp_row_class, max_display=20, show=False)
                    fig = plt.gcf()
                    fig.tight_layout()
                    # Use string name for filename
                    fig.savefig(os.path.join(args.shap_out, f"shap_waterfall_local_{class_name_str}.png"),
                                dpi=220, bbox_inches="tight")
                    plt.close(fig); gc.collect()
                except Exception as e:
                    print(f"Failed to generate local waterfall plot for {class_name_str}: {e}")
                    plt.close('all'); gc.collect()

                # 3) Beeswarm
                try:
                    # Use integer index class_idx for slicing
                    shap.plots.beeswarm(shap_values[:, :, class_idx], max_display=25, show=False)
                    fig = plt.gcf()
                    fig.tight_layout()
                    # Use string name for filename
                    fig.savefig(os.path.join(args.shap_out, f"shap_beeswarm_{class_name_str}.png"),
                                dpi=220, bbox_inches="tight")
                    plt.close(fig); gc.collect()
                except Exception as e:
                    print(f"Failed to generate beeswarm plot for {class_name_str}: {e}")
                    plt.close('all'); gc.collect()

            print(f"Saved all SHAP images to {args.shap_out}")

        except Exception as e:
            print("SHAP explanation step failed:", e)
            traceback.print_exc()

    finally:
        emissions: Union[float, None] = tracker.stop() # tracker.stop() can return None
        emissions_str = f"{emissions:.6f}" if emissions is not None else "N/A"
        print(f"Emissions report saved to 'reports/' directory. Total emissions: {emissions_str} kg CO₂eq")


if __name__ == "__main__":
    main()