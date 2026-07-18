"""
shap_explain.py
================
Global and local explainability via SHAP (SHapley Additive exPlanations).

Global:
    - SHAP summary plot (beeswarm)
    - SHAP bar plot (mean |SHAP value| ranking)
Local:
    - Individual patient waterfall/force-style explanation

Tree models (Random Forest, XGBoost, LightGBM) use ``shap.TreeExplainer``
(exact, fast). Logistic Regression uses ``shap.LinearExplainer``.

If the ``shap`` package is not installed, every public function in this
module raises a clear ``ImportError`` pointing to the install command,
EXCEPT :func:`permutation_importance_fallback`, which provides a
model-agnostic, dependency-light global-importance alternative built on
scikit-learn's permutation importance so the explainability stage of the
pipeline can still run end-to-end without SHAP installed.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cvdrisk.config import FIGURES_DIR, RANDOM_SEED

logger = logging.getLogger(__name__)


def _require_shap():
    """Import shap lazily with a clear, actionable error if missing.

    Returns
    -------
    module
        The imported ``shap`` module.

    Raises
    ------
    ImportError
        If shap is not installed.
    """
    try:
        import shap
        return shap
    except ImportError as exc:
        raise ImportError(
            "shap is required for SHAP-based explainability. Install it with: "
            "pip install shap"
        ) from exc


def compute_shap_values(estimator, X_background: pd.DataFrame, X_explain: pd.DataFrame):
    """Compute SHAP values for ``X_explain`` using the appropriate explainer.

    Parameters
    ----------
    estimator : Any
        Fitted sklearn-compatible classifier (tree-based or linear).
    X_background : pd.DataFrame
        Background/reference dataset (typically a sample of the training
        set) used by ``TreeExplainer``/``LinearExplainer`` to estimate
        feature distributions/expected values.
    X_explain : pd.DataFrame
        Rows to explain.

    Returns
    -------
    shap.Explanation
        SHAP values object, indexable and plottable by every shap.plots.*
        function.
    """
    shap = _require_shap()
    model_type = type(estimator).__name__

    if model_type in ("RandomForestClassifier", "XGBClassifier", "LGBMClassifier"):
        # XGBoost and LightGBM raise NotImplementedError when the dataset
        # contains one-hot encoded columns that were originally categorical,
        # because their native categorical-split path is unsupported in SHAP's
        # TreeExplainer with the default "interventional" feature perturbation.
        # "tree_path_dependent" uses the tree structure itself as the background
        # distribution and requires no separate background dataset, avoiding
        # the issue entirely. RandomForest is unaffected but uses the same
        # path for consistency and speed.
        if model_type in ("XGBClassifier", "LGBMClassifier"):
            explainer = shap.TreeExplainer(
                estimator, feature_perturbation="tree_path_dependent"
            )
        else:
            explainer = shap.TreeExplainer(estimator, X_background)
        shap_values = explainer(X_explain)
        # Binary classifiers: TreeExplainer may return a 3D array
        # (n_samples, n_features, n_classes); keep the positive class.
        if hasattr(shap_values, "values") and shap_values.values.ndim == 3:
            shap_values = shap_values[:, :, 1]
    elif model_type == "LogisticRegression":
        explainer = shap.LinearExplainer(estimator, X_background)
        shap_values = explainer(X_explain)
    else:
        explainer = shap.Explainer(estimator.predict_proba, X_background)
        shap_values = explainer(X_explain)

    return shap_values


def plot_shap_summary(
    shap_values, out_path: Path = FIGURES_DIR / "shap_summary_beeswarm.png"
) -> Path:
    """Save a SHAP beeswarm summary plot (global explainability).

    Parameters
    ----------
    shap_values : shap.Explanation
        Output of :func:`compute_shap_values`.
    out_path : Path
        Output file path.

    Returns
    -------
    Path
        Path to the saved PNG.
    """
    shap = _require_shap()
    plt.figure(figsize=(10, 8))
    shap.plots.beeswarm(shap_values, show=False)
    plt.title("SHAP Summary Plot (Beeswarm) -- Global Feature Impact")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    return out_path


def plot_shap_bar(
    shap_values, out_path: Path = FIGURES_DIR / "shap_bar_importance.png"
) -> Path:
    """Save a SHAP mean-|value| bar plot (global feature ranking).

    Parameters
    ----------
    shap_values : shap.Explanation
        Output of :func:`compute_shap_values`.
    out_path : Path
        Output file path.

    Returns
    -------
    Path
        Path to the saved PNG.
    """
    shap = _require_shap()
    plt.figure(figsize=(10, 8))
    shap.plots.bar(shap_values, show=False)
    plt.title("SHAP Feature Importance (Mean |SHAP value|)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    return out_path


def plot_shap_local_explanation(
    shap_values, row_index: int, out_path: Path | None = None
) -> Path:
    """Save a SHAP waterfall plot explaining a single patient's prediction.

    Parameters
    ----------
    shap_values : shap.Explanation
        Output of :func:`compute_shap_values`.
    row_index : int
        Positional index (within the explained batch) of the patient to
        explain.
    out_path : Path, optional
        Output file path; defaults to
        ``FIGURES_DIR / f"shap_local_patient_{row_index}.png"``.

    Returns
    -------
    Path
        Path to the saved PNG.
    """
    shap = _require_shap()
    if out_path is None:
        out_path = FIGURES_DIR / f"shap_local_patient_{row_index}.png"
    plt.figure(figsize=(10, 6))
    shap.plots.waterfall(shap_values[row_index], show=False)
    plt.title(f"SHAP Local Explanation -- Patient #{row_index}")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    return out_path


def shap_feature_ranking_table(shap_values, feature_names: list[str]) -> pd.DataFrame:
    """Tabulate mean |SHAP value| per feature, ranked descending.

    Parameters
    ----------
    shap_values : shap.Explanation
        Output of :func:`compute_shap_values`.
    feature_names : list[str]
        Column names, in the same order as ``shap_values.values``' last axis.

    Returns
    -------
    pd.DataFrame
        Columns: feature, mean_abs_shap, rank.
    """
    mean_abs = np.abs(shap_values.values).mean(axis=0)
    df = pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs})
    df = df.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    df["rank"] = df.index + 1
    return df


# --------------------------------------------------------------------------- 
# Dependency-light fallback (no shap required)
# --------------------------------------------------------------------------- 
def permutation_importance_fallback(
    estimator,
    X: pd.DataFrame,
    y: pd.Series,
    scoring: str = "roc_auc",
    n_repeats: int = 10,
    random_state: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Model-agnostic global feature importance via sklearn's permutation
    importance, usable as a SHAP-free fallback or as a cross-check.

    Unlike SHAP values, permutation importance is NOT additive/local --
    it only supports the global-importance use case, not individual
    patient explanations. It answers "how much does shuffling this
    feature degrade model performance", which correlates with but is
    conceptually distinct from SHAP's "how much did this feature's value
    push THIS prediction".

    Parameters
    ----------
    estimator : Any
        Fitted sklearn-compatible classifier.
    X : pd.DataFrame
        Features to evaluate on (e.g. a held-out validation/test split).
    y : pd.Series
        True labels.
    scoring : str
        Any sklearn scorer name (default "roc_auc").
    n_repeats : int
        Number of shuffles per feature, for a stable estimate.
    random_state : int
        Seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Columns: feature, importance_mean, importance_std, rank;
        sorted descending by importance_mean.
    """
    from sklearn.inspection import permutation_importance

    result = permutation_importance(
        estimator, X, y, scoring=scoring, n_repeats=n_repeats,
        random_state=random_state, n_jobs=-1,
    )
    df = pd.DataFrame({
        "feature": X.columns,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    }).sort_values("importance_mean", ascending=False).reset_index(drop=True)
    df["rank"] = df.index + 1
    return df


def plot_permutation_importance(
    importance_df: pd.DataFrame,
    out_path: Path = FIGURES_DIR / "permutation_importance.png",
    top_n: int = 20,
    title: str = "Permutation Feature Importance (SHAP-free fallback)",
) -> Path:
    """Bar chart of the top-N permutation importances with error bars.

    Parameters
    ----------
    importance_df : pd.DataFrame
        Output of :func:`permutation_importance_fallback`.
    out_path : Path
        Output file path.
    top_n : int
        Number of top features to display.
    title : str
        Plot title.

    Returns
    -------
    Path
        Path to the saved PNG.
    """
    top = importance_df.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, max(4, 0.35 * len(top))))
    ax.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"], color="#4C72B0")
    ax.set_xlabel("Decrease in ROC-AUC when feature is permuted")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
