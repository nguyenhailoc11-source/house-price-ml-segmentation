"""
Supervised Regression, Unsupervised Clustering, and 4-Tier Classification Suite.

Reproduces the three modeling stages of the VNU-HUS Ames Housing study:
1. Regression: KNN, Linear (Pseudoinverse), Ridge (L2, lambda=10), and MLP.
2. Clustering on Top-10 PCA: K-Means (k=4), GMM (k=9), and DBSCAN (eps=4.3766).
3. 4-Tier Classification on Raw (281) & PCA 1/3 (94): KNN, Gaussian NB, Multinomial LogReg.
"""

import inspect
import math
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPRegressor


def pseudoinverse_linear_fit_predict(
    X_train: np.ndarray, y_train: np.ndarray, X_eval: np.ndarray
) -> np.ndarray:
    """Closed-form OLS via Moore-Penrose pseudoinverse: beta = X_b^+ y."""
    ones_tr = np.ones((X_train.shape[0], 1))
    ones_ev = np.ones((X_eval.shape[0], 1))
    Xb_tr = np.hstack([ones_tr, X_train])
    Xb_ev = np.hstack([ones_ev, X_eval])
    beta = np.linalg.pinv(Xb_tr) @ y_train
    return Xb_ev @ beta


def evaluate_regression_suite(
    X_raw: np.ndarray,
    X_pca: np.ndarray,
    y: np.ndarray,
    random_state: int = 42,
) -> pd.DataFrame:
    """Evaluate KNN, Linear, Ridge (alpha=10), and MLP across 4:1, 7:3, and 6:4 splits."""
    splits = [("4:1", 0.2), ("7:3", 0.3), ("6:4", 0.4)]
    datasets = [("Raw (281d)", X_raw), ("PCA (50d)", X_pca)]
    records: List[Dict[str, object]] = []

    for ds_name, X_mat in datasets:
        for ratio_label, test_size in splits:
            X_tr, X_te, y_tr, y_te = train_test_split(
                X_mat, y, test_size=test_size, random_state=random_state
            )

            # 1. KNN Regression (K=5)
            knn = KNeighborsRegressor(n_neighbors=5)
            knn.fit(X_tr, y_tr)
            p_tr, p_te = knn.predict(X_tr), knn.predict(X_te)
            records.append(_reg_row("KNN (K=5)", ds_name, ratio_label, y_tr, p_tr, y_te, p_te))

            # 2. Linear Regression (Pseudoinverse)
            p_tr = pseudoinverse_linear_fit_predict(X_tr, y_tr, X_tr)
            p_te = pseudoinverse_linear_fit_predict(X_tr, y_tr, X_te)
            records.append(_reg_row("Linear Regression", ds_name, ratio_label, y_tr, p_tr, y_te, p_te))

            # 3. Ridge Regression (lambda = 10)
            ridge = Ridge(alpha=10.0, random_state=random_state)
            ridge.fit(X_tr, y_tr)
            p_tr, p_te = ridge.predict(X_tr), ridge.predict(X_te)
            records.append(_reg_row("Ridge (lambda=10)", ds_name, ratio_label, y_tr, p_tr, y_te, p_te))

            # 4. MLP Regression (Regularized + Early Stopping)
            mlp = MLPRegressor(
                hidden_layer_sizes=(128, 64),
                alpha=0.1,
                early_stopping=True,
                max_iter=800,
                random_state=random_state,
            )
            mlp.fit(X_tr, y_tr)
            p_tr, p_te = mlp.predict(X_tr), mlp.predict(X_te)
            records.append(_reg_row("MLP (Regularized)", ds_name, ratio_label, y_tr, p_tr, y_te, p_te))

    return pd.DataFrame(records)


def _reg_row(
    model: str,
    dataset: str,
    split: str,
    y_tr: np.ndarray,
    p_tr: np.ndarray,
    y_te: np.ndarray,
    p_te: np.ndarray,
) -> Dict[str, object]:
    tr_r2 = float(r2_score(y_tr, p_tr))
    te_r2 = float(r2_score(y_te, p_te))
    rmse = float(math.sqrt(mean_squared_error(y_te, p_te)))
    mae = float(mean_absolute_error(y_te, p_te))
    return {
        "Model": model,
        "Dataset": dataset,
        "Split": split,
        "Train_R2": round(tr_r2, 4),
        "Test_R2": round(te_r2, 4),
        "Gap": round(tr_r2 - te_r2, 4),
        "Test_RMSE": round(rmse, 2),
        "Test_MAE": round(mae, 2),
    }


def evaluate_clustering_suite(
    X_pca: np.ndarray,
    y_price: np.ndarray,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Cluster homes in the Top-10 Principal Component subspace (1460 x 10)
    using K-Means (k=4), GMM (k=9), and DBSCAN (eps=4.3766, min_samples=10).
    """
    X_cluster = X_pca[:, :10]
    results: List[Dict[str, object]] = []

    km = KMeans(n_clusters=4, n_init=10, random_state=random_state)
    km_labels = km.fit_predict(X_cluster)
    results.append(_cluster_metrics("K-Means (k=4)", X_cluster, km_labels, y_price))

    gmm = GaussianMixture(n_components=9, random_state=random_state)
    gmm_labels = gmm.fit_predict(X_cluster)
    results.append(_cluster_metrics("GMM (k=9)", X_cluster, gmm_labels, y_price))

    db = DBSCAN(eps=4.3766, min_samples=10)
    db_labels = db.fit_predict(X_cluster)
    results.append(_cluster_metrics("DBSCAN (eps=4.3766)", X_cluster, db_labels, y_price))

    return pd.DataFrame(results)


def _cluster_metrics(
    name: str,
    X_cluster: np.ndarray,
    labels: np.ndarray,
    y_price: np.ndarray,
) -> Dict[str, object]:
    valid_mask = labels != -1
    noise_ratio = float(np.mean(~valid_mask))
    X_val = X_cluster[valid_mask]
    lbl_val = labels[valid_mask]
    y_val = y_price[valid_mask]

    uniq = np.unique(lbl_val)
    n_clusters = len(uniq)
    sil = float(silhouette_score(X_val, lbl_val)) if n_clusters > 1 else float("nan")
    dbi = float(davies_bouldin_score(X_val, lbl_val)) if n_clusters > 1 else float("nan")
    chi = float(calinski_harabasz_score(X_val, lbl_val)) if n_clusters > 1 else float("nan")

    groups = [y_val[lbl_val == c] for c in uniq]
    f_stat, _ = sp_stats.f_oneway(*groups)
    kw_stat, _ = sp_stats.kruskal(*groups)

    grand_mean = float(np.mean(y_val))
    ss_total = float(np.sum((y_val - grand_mean) ** 2))
    ss_between = float(sum(len(g) * (float(np.mean(g)) - grand_mean) ** 2 for g in groups))
    eta_sq = ss_between / ss_total if ss_total > 0 else 0.0

    return {
        "Algorithm": name,
        "Clusters": n_clusters,
        "Noise_Pct": round(noise_ratio * 100, 2),
        "Silhouette": round(sil, 4),
        "Davies_Bouldin": round(dbi, 4),
        "Calinski_Harabasz": round(chi, 2),
        "ANOVA_F": round(float(f_stat), 2),
        "Kruskal_H": round(float(kw_stat), 2),
        "Eta_Squared": round(eta_sq, 4),
    }


def _build_multinomial_logreg(random_state: int = 42) -> LogisticRegression:
    """Create a Multinomial LogisticRegression compatible across scikit-learn 1.2 - 1.7+."""
    kwargs = {"solver": "lbfgs", "max_iter": 5000, "random_state": random_state}
    sig = inspect.signature(LogisticRegression.__init__)
    if "multi_class" in sig.parameters:
        kwargs["multi_class"] = "multinomial"
    return LogisticRegression(**kwargs)


def evaluate_classification_suite(
    X_raw: np.ndarray,
    y_tiers: np.ndarray,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, float]:
    """
    Evaluate 4-tier market classification on Raw (281d) and PCA 1/3 (94d)
    across stratified 8:2, 7:3, and 6:4 splits.
    """
    n_pca_cls = math.ceil(X_raw.shape[1] / 3)  # ceil(281 / 3) = 94 components
    pca_cls = PCA(n_components=n_pca_cls, random_state=random_state)
    X_pca94 = pca_cls.fit_transform(X_raw)
    pca94_var = float(np.sum(pca_cls.explained_variance_ratio_))

    datasets = [("Raw (281d)", X_raw), (f"PCA 1/3 ({n_pca_cls}d)", X_pca94)]
    splits = [("8:2", 0.2), ("7:3", 0.3), ("6:4", 0.4)]
    records: List[Dict[str, object]] = []

    for ds_name, X_mat in datasets:
        for ratio_label, test_size in splits:
            X_tr, X_te, y_tr, y_te = train_test_split(
                X_mat,
                y_tiers,
                test_size=test_size,
                stratify=y_tiers,
                random_state=random_state,
            )

            classifiers = [
                (
                    "KNN (K=7)",
                    KNeighborsClassifier(
                        n_neighbors=7, weights="uniform", metric="minkowski", p=2
                    ),
                ),
                ("Gaussian Naive Bayes", GaussianNB()),
                (
                    "Multinomial Logistic Regression",
                    _build_multinomial_logreg(random_state=random_state),
                ),
            ]

            for clf_name, clf in classifiers:
                clf.fit(X_tr, y_tr)
                p_tr = clf.predict(X_tr)
                p_te = clf.predict(X_te)
                records.append(
                    {
                        "Dataset": ds_name,
                        "Split": ratio_label,
                        "Model": clf_name,
                        "Train_Acc": round(float(accuracy_score(y_tr, p_tr)), 4),
                        "Test_Acc": round(float(accuracy_score(y_te, p_te)), 4),
                        "Train_Macro_F1": round(
                            float(f1_score(y_tr, p_tr, average="macro")), 4
                        ),
                        "Test_Macro_F1": round(
                            float(f1_score(y_te, p_te, average="macro")), 4
                        ),
                        "Test_Macro_Prec": round(
                            float(
                                precision_score(
                                    y_te, p_te, average="macro", zero_division=0
                                )
                            ),
                            4,
                        ),
                        "Test_Macro_Rec": round(
                            float(recall_score(y_te, p_te, average="macro")), 4
                        ),
                    }
                )

    df_cls = pd.DataFrame(records).sort_values(
        by="Test_Macro_F1", ascending=False, ignore_index=True
    )
    return df_cls, pca94_var
