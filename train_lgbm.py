import argparse
import json
import os

import joblib
import pandas as pd
# training the model
from sklearn.feature_extraction.text import TfidfVectorizer
# --- MODIFIED: Import LGBM ---
from lightgbm import LGBMClassifier
# ------------------------------
from sklearn.metrics import (
    accuracy_score, classification_report, f1_score, roc_curve, roc_auc_score, auc
)
import matplotlib
matplotlib.use("Agg")  # headless, non-interactive backend for saving figures
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
# pipeline
from sklearn.pipeline import Pipeline
# code carbon
from codecarbon.emissions_tracker import EmissionsTracker

# NEW: shap/numpy for explanations
import numpy as np
import shap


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


# --- MODIFIED: Build pipeline with LGBM ---
def build_pipeline() -> Pipeline:
    """
    Constructs the Scikit-learn pipeline with TF-IDF and a LightGBM classifier.
    """
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),  # both single and two word phrases for n gram
                    min_df=3,     # very rare words
                    max_df=0.95,  # very common words
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
            ),
            (
                "clf",
                LGBMClassifier(
                    n_estimators=300,       # More trees
                    learning_rate=0.1,
                    num_leaves=31,
                    class_weight="balanced", # Handle imbalanced classes
                    n_jobs=-1,               # Use all available CPU cores
                    random_state=42,
                ),
            ),
        ]
    )
# ----------------------------------------


def main():
    """
    Main function to run the data loading, training, and evaluation pipeline.
    """
    parser = argparse.ArgumentParser(description="Train MindCue text classifier")
    parser.add_argument("--data_path", default="Combined Data.csv",
                        help="CSV with columns: statement/text, status/label")
    parser.add_argument("--model_out", default="models/mindcue_textclf_lgbm.joblib")
    parser.add_argument("--labels_out", default="models/labels.json")
    parser.add_argument("--metrics_out", default="static/performance_metrics_lgbm.json",
                        help="Path to save model performance metrics JSON.")
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--random_state", type=int, default=42)
    parser.add_argument("--subsample", type=int, default=0, help="Optional: train on N rows (stratified). 0 = full")
    parser.add_argument("--shap_out", default="reports/shap_lgbm", help="Directory to save SHAP plots")
    args = parser.parse_args()

    # --- Initialize the tracker manually ---
    tracker = EmissionsTracker(output_dir="reports/", project_name="mindcue_training_lgbm")

    try:
        # --- Start tracking emissions ---
        tracker.start()

        # Ensure the output directories exist
        os.makedirs(os.path.dirname(args.model_out), exist_ok=True)
        os.makedirs(args.shap_out, exist_ok=True)
        os.makedirs(os.path.dirname(args.metrics_out), exist_ok=True)


        print("Loading data...")
        df = load_data(args.data_path)

        # Optional stratified subsample for faster training on weak machines
        if args.subsample and args.subsample > 0 and args.subsample < len(df):
            print(f"Subsampling to {args.subsample} rows...")
            df = df.groupby("label", group_keys=False).apply(lambda x: x.sample(
                frac=min(1.0, args.subsample / len(df)), random_state=args.random_state
            ))
            df = df.sample(frac=1, random_state=args.random_state).reset_index(drop=True)

        X = df["text"].values
        y = df["label"].values

        # --- NEW: Save labels for app.py ---
        # Save the unique labels to a file
        unique_labels = sorted(list(np.unique(y)))
        with open(args.labels_out, "w", encoding="utf-8") as f:
            json.dump(unique_labels, f, ensure_ascii=False, indent=4)
        print(f"Saved label list to {args.labels_out}")
        # -----------------------------------


        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=args.test_size, random_state=args.random_state, stratify=y
        )

        print("Building and training the LGBM pipeline...")
        pipe = build_pipeline()
        pipe.fit(X_train, y_train)

        # --- Save the model ---
        print(f"Saving model to {args.model_out}...")
        joblib.dump(pipe, args.model_out, compress=3)
        print("Model saved.")
        # --------------------

        # Evaluate
        print("Evaluating model performance...")
        y_pred = pipe.predict(X_test)
        try:
            acc = accuracy_score(y_test, y_pred)
            macro_f1 = f1_score(y_test, y_pred, average="macro")
            report = classification_report(y_test, y_pred, digits=3, target_names=unique_labels)
            print(f"\nAccuracy: {acc:.4f}\nMacro F1: {macro_f1:.4f}")
            print("\nClassification Report:\n", report)
            # ---  Save metrics to a JSON file, for final webpage ---
            metrics = {
                "accuracy": acc,
                "macro_f1_score": macro_f1,
                "classification_report": report
            }

            # ROC curve and AUC (works for binary; adapt as needed for multiclass)
            try:
                # One-vs-Rest (OvR) AUC for multiclass
                y_pred_proba = pipe.predict_proba(X_test)
                plt.figure()
                for i, class_label in enumerate(unique_labels):
                    fpr, tpr, _ = roc_curve(y_test, y_pred_proba[:, i], pos_label=class_label)
                    roc_auc = auc(fpr, tpr)
                    plt.plot(fpr, tpr, lw=2, label=f'ROC {class_label} (area = {roc_auc:.2f})')

                plt.plot([0, 1], [0, 1], color='darkblue', lw=2, linestyle='--')
                plt.xlim([0.0, 1.0])
                plt.ylim([0.0, 1.05])
                plt.xlabel('False Positive Rate')
                plt.ylabel('True Positive Rate')
                plt.title('Receiver Operating Characteristic (ROC) - OvR')
                plt.legend(loc="lower right")
                plt.tight_layout()
                plt.savefig(os.path.join(args.shap_out, "roc_curve_lgbm.png"), dpi=200, bbox_inches="tight")
                plt.close()
                metrics["roc_auc_ovr_plot"] = "roc_curve_lgbm.png"

            except Exception as e:
                print(f"Could not generate ROC plot: {e}")

            with open(args.metrics_out, "w", encoding="utf-8") as f:
                json.dump(metrics, f, ensure_ascii=False, indent=4)
            print(f"Saved performance metrics to {args.metrics_out}")
            # ----------------------------------------
        except Exception as e:
            print(f"Evaluation failed: {e}")

        # --- MODIFIED AGAIN: SHAP block for Tree models (Loop through ALL classes) ---
        import gc, traceback

        try:
            print("Computing SHAP explanations for ALL classes (Explicit Tree Explainer)...")
            vectorizer = pipe.named_steps["tfidf"]
            clf = pipe.named_steps["clf"] # Get the trained LGBMClassifier object

            # Work in TF-IDF feature space (sparse)
            X_test_tfidf  = vectorizer.transform(X_test)
            feature_names = vectorizer.get_feature_names_out()
            classes_ = clf.classes_ # Get all class names

            # Explain a small slice of test data; MUST convert to dense for TreeExplainer
            sample_rows = int(min(64, X_test_tfidf.shape[0]))
            X_test_dense_sample = X_test_tfidf[:sample_rows].toarray()

            # Pass the classifier object directly to shap.Explainer
            explainer = shap.Explainer(clf, feature_names=feature_names)
            shap_values = explainer(X_test_dense_sample) # Get SHAP values object

            # --- Loop through each class index ---
            for class_idx, class_name in enumerate(classes_):
                print(f"--- Generating SHAP plots for class: {class_name} ---")

                # 1) Global bar (mean |SHAP|)
                try:
                    shap.plots.bar(shap_values[:, :, class_idx], max_display=25, show=False)
                    fig = plt.gcf()
                    fig.tight_layout()
                    # Modify filename to include class name
                    fig.savefig(os.path.join(args.shap_out, f"shap_bar_global_{class_name}.png"),
                                dpi=220, bbox_inches="tight")
                    plt.close(fig); gc.collect()
                except Exception as e:
                    print(f"Failed to generate global bar plot for {class_name}: {e}")
                    plt.close('all'); gc.collect() # Close any open figures

                # 2) Local waterfall (for the first sample, row_idx=0)
                try:
                    row_idx = 0
                    # Create a new Explanation object just for the specific row and class
                    exp_row_class = shap.Explanation(
                        values=shap_values.values[row_idx, :, class_idx],
                        base_values=shap_values.base_values[row_idx, class_idx],
                        data=shap_values.data[row_idx], # Original feature values for the row
                        feature_names=feature_names
                    )
                    shap.plots.waterfall(exp_row_class, max_display=20, show=False)
                    fig = plt.gcf()
                    fig.tight_layout()
                    # Modify filename to include class name
                    fig.savefig(os.path.join(args.shap_out, f"shap_waterfall_local_{class_name}.png"),
                                dpi=220, bbox_inches="tight")
                    plt.close(fig); gc.collect()
                except Exception as e:
                    print(f"Failed to generate local waterfall plot for {class_name}: {e}")
                    plt.close('all'); gc.collect() # Close any open figures


                # 3) Beeswarm
                try:
                    shap.plots.beeswarm(shap_values[:, :, class_idx], max_display=25, show=False)
                    fig = plt.gcf()
                    fig.tight_layout()
                    # Modify filename to include class name
                    fig.savefig(os.path.join(args.shap_out, f"shap_beeswarm_{class_name}.png"),
                                dpi=220, bbox_inches="tight")
                    plt.close(fig); gc.collect()
                except Exception as e:
                    print(f"Failed to generate beeswarm plot for {class_name}: {e}")
                    plt.close('all'); gc.collect() # Close any open figures

            print(f"Saved all SHAP images to {args.shap_out}")
            # --- End of class loop ---

        except Exception as e:
            print("SHAP explanation step failed:", e)
            traceback.print_exc()

    # ... rest of your main function ...
    finally:
        _ = tracker.stop()
        print("Emissions report saved to 'reports/' directory.")

if __name__ == "__main__":
    main()