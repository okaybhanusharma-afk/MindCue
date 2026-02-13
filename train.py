import argparse
import json
import os

import joblib
import pandas as pd
# training the model
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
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


# build a pipeline, TfID Vectorisation & Logistic Regression
def build_pipeline() -> Pipeline:
    """
    Constructs the Scikit-learn pipeline with a vectorizer and a classifier.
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
                LogisticRegression(
                    max_iter=1500,
                    class_weight="balanced",
                    n_jobs=-1,  # Use all available CPU cores
                ),
            ),
        ]
    )


def main():
    """
    Main function to run the data loading, training, and evaluation pipeline.
    """
    parser = argparse.ArgumentParser(description="Train MindCue text classifier")
    parser.add_argument("--data_path", default="Combined Data.csv",
                        help="CSV with columns: statement/text, status/label")
    parser.add_argument("--model_out", default="models/mindcue_textclf.joblib")
    parser.add_argument("--labels_out", default="models/labels.json")
    parser.add_argument("--metrics_out", default="static/performance_metrics.json",
                        help="Path to save model performance metrics JSON.")
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--random_state", type=int, default=42)
    parser.add_argument("--subsample", type=int, default=0, help="Optional: train on N rows (stratified). 0 = full")
    # NEW: where to save SHAP images
    parser.add_argument("--shap_out", default="reports/shap", help="Directory to save SHAP plots")
    args = parser.parse_args()

    # --- Initialize the tracker manually ---
    tracker = EmissionsTracker(output_dir="reports/", project_name="mindcue_training")

    try:
        # --- Start tracking emissions ---
        tracker.start()

        # Ensure the output directories exist
        os.makedirs(os.path.dirname(args.model_out), exist_ok=True)
        os.makedirs(args.shap_out, exist_ok=True)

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

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=args.test_size, random_state=args.random_state, stratify=y
        )

        print("Building and training the pipeline...")
        pipe = build_pipeline()
        pipe.fit(X_train, y_train)

        # Evaluate
        print("Evaluating model performance...")
        y_pred = pipe.predict(X_test)
        try:
            acc = accuracy_score(y_test, y_pred)
            macro_f1 = f1_score(y_test, y_pred, average="macro")
            report = classification_report(y_test, y_pred, digits=3)
            print(f"\nAccuracy: {acc:.4f}\nMacro F1: {macro_f1:.4f}")
            print("\nClassification Report:\n", report)
            # ---  Save metrics to a JSON file, for final webpage ---
            metrics = {
                "accuracy": acc,
                "macro_f1_score": macro_f1
            }

            # ROC curve and AUC (works for binary; adapt as needed for multiclass)
            try:
                y_pred_proba = pipe.predict_proba(X_test)[:, 1]
                fpr, tpr, _ = roc_curve(y_test, y_pred_proba, pos_label=pipe.classes_[1] if len(pipe.classes_) > 1 else None)
                roc_auc = auc(fpr, tpr)
                plt.figure()
                plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.4f})')
                plt.plot([0, 1], [0, 1], color='darkblue', lw=2, linestyle='--')
                plt.xlim([0.0, 1.0])
                plt.ylim([0.0, 1.05])
                plt.xlabel('False Positive Rate')
                plt.ylabel('True Positive Rate')
                plt.title('Receiver Operating Characteristic (ROC)')
                plt.legend(loc="lower right")
                plt.tight_layout()
                plt.savefig(os.path.join(args.shap_out, "roc_curve.png"), dpi=200, bbox_inches="tight")
                plt.close()
            except Exception as _:
                pass

            with open(args.metrics_out, "w", encoding="utf-8") as f:
                json.dump(metrics, f, ensure_ascii=False, indent=4)
            print(f"Saved performance metrics to {args.metrics_out}")
            # ----------------------------------------
        except Exception as e:
            print(f"Evaluation failed: {e}")

        # --- SHAP explanations (sparse-safe, version-robust) ---
        # THIS BLOCK IS NOW CORRECTLY UN-INDENTED
        import gc, traceback

        def _safe_logit(x, eps=1e-10):
            x = np.clip(x, eps, 1.0 - eps)
            return np.log(x / (1.0 - x))

        try:
            print("Computing SHAP explanations (sparse, log-odds)…")
            vectorizer = pipe.named_steps["tfidf"]
            clf = pipe.named_steps["clf"]

            # Work in TF-IDF feature space (sparse)
            X_train_tfidf = vectorizer.transform(X_train)
            X_test_tfidf  = vectorizer.transform(X_test)
            feature_names = vectorizer.get_feature_names_out()
            classes_ = getattr(clf, "classes_", np.array(["class_0"]))

            # Representative sparse background
            bg = X_train_tfidf[:min(200, X_train_tfidf.shape[0])]

            # Resolve a callable logit link across SHAP versions
            link_fn = getattr(getattr(shap, "links", object()), "logit", None)
            if not callable(link_fn):
                link_fn = _safe_logit  # fallback callable

            # Prefer Independent sparse masker when available
            if hasattr(shap, "maskers") and hasattr(shap.maskers, "Independent"):
                masker = shap.maskers.Independent(bg)
                explainer = shap.LinearExplainer(clf, masker, link=link_fn)
            else:
                # Older SHAP: pass sparse background directly
                explainer = shap.LinearExplainer(
                    clf,
                    bg,
                    feature_perturbation="interventional",
                    link=link_fn
                )

            # Explain a small slice of test; keep it sparse for speed/accuracy
            sample_rows = int(min(64, X_test_tfidf.shape[0]))
            shap_exp = explainer(X_test_tfidf[:sample_rows])  # may be (n, C, d)

            # Choose a class to visualize (predicted class of first sample)
            pred_first = pipe.predict([X_test[0]])[0]
            try:
                class_idx = int(np.where(classes_ == pred_first)[0][0])
            except Exception:
                class_idx = 0

            # Slice class dimension if needed
            vals = shap_exp.values
            if getattr(vals, "ndim", 2) == 3:
                exp_cls = shap.Explanation(
                    values=vals[:, class_idx, :],
                    base_values=(np.array(shap_exp.base_values)[:, class_idx]
                                 if np.ndim(shap_exp.base_values) > 1 else shap_exp.base_values),
                    data=None,
                    feature_names=feature_names,
                )
            else:
                exp_cls = shap_exp

            # 1) Global bar (mean |SHAP|)
            shap.plots.bar(exp_cls, max_display=25, show=False)
            fig = plt.gcf()
            fig.tight_layout()
            fig.savefig(os.path.join(args.shap_out, f"shap_bar_global_{classes_[class_idx]}.png"),
                        dpi=220, bbox_inches="tight")
            plt.close(fig); gc.collect()

            # 2) Local waterfall and local bar for one instance (densify just one row)
            row_idx = 0
            x_row_dense = X_test_tfidf[row_idx].toarray().ravel()
            base_vals = exp_cls.base_values
            base_row = (np.array(base_vals)[row_idx] if np.ndim(base_vals) else base_vals)
            exp_row = shap.Explanation(
                values=exp_cls.values[row_idx],
                base_values=base_row,
                data=x_row_dense,
                feature_names=feature_names,
            )

            shap.plots.waterfall(exp_row, max_display=20, show=False)
            fig = plt.gcf()
            fig.tight_layout()
            fig.savefig(os.path.join(args.shap_out, f"shap_waterfall_{classes_[class_idx]}.png"),
                        dpi=220, bbox_inches="tight")
            plt.close(fig); gc.collect()

            shap.plots.bar(exp_row, max_display=20, show=False)
            fig = plt.gcf()
            fig.tight_layout()
            fig.savefig(os.path.join(args.shap_out, f"shap_bar_local_{classes_[class_idx]}.png"),
                        dpi=220, bbox_inches="tight")
            plt.close(fig); gc.collect()

            # 3) Beeswarm only if small vocab/sample
            if len(feature_names) <= 12000 and sample_rows <= 64:
                shap.plots.beeswarm(exp_cls, max_display=25, show=False)
                fig = plt.gcf()
                fig.tight_layout()
                fig.savefig(os.path.join(args.shap_out, f"shap_beeswarm_{classes_[class_idx]}.png"),
                            dpi=220, bbox_inches="tight")
                plt.close(fig); gc.collect()
            else:
                print("Skipping beeswarm due to size constraints.")

            print(f"Saved SHAP images to {args.shap_out}")
        except Exception as e:
            print("SHAP explanation step failed:", e)
            traceback.print_exc()


    # ... end of SHAP try/except above ...
    finally:
        _ = tracker.stop()
        print("Emissions report saved to 'reports/' directory.")


if __name__ == "__main__":
    main()