"""Automated QA & Reproducibility Tests for the Ames Housing ML Pipeline."""

import numpy as np
from src.preprocessing import (
    apply_dimensionality_reduction,
    create_price_tiers,
    load_and_preprocess,
)
from src.models import (
    evaluate_classification_suite,
    evaluate_clustering_suite,
    evaluate_regression_suite,
)


def test_preprocessing_and_pca_invariants() -> None:
    X_df, y, stats = load_and_preprocess("data/train.csv")
    assert X_df.shape == (1460, 281)
    assert len(y) == 1460
    assert stats["initial_missing"] in (6965, 7829)
    assert stats["final_missing"] == 0
    assert stats["n_numeric_scaled"] == 34

    dr = apply_dimensionality_reduction(X_df, n_components=50, random_state=42)
    assert dr["X_pca"].shape == (1460, 50)
    assert dr["X_svd"].shape == (1460, 50)
    # Report: ~88.98% PCA and ~88.77% TruncatedSVD explained variance retained
    assert 0.88 <= dr["pca_variance_retained"] <= 0.91
    assert 0.88 <= dr["svd_variance_retained"] <= 0.91


def test_price_tiers_and_models() -> None:
    X_df, y, _ = load_and_preprocess("data/train.csv")
    dr = apply_dimensionality_reduction(X_df, n_components=50, random_state=42)

    tiers = create_price_tiers(y)
    counts = tiers.value_counts().sort_index().tolist()
    assert counts == [365, 367, 361, 367]

    df_reg = evaluate_regression_suite(X_df.values, dr["X_pca"], y.values, random_state=42)
    ridge_best = df_reg[
        (df_reg["Model"] == "Ridge (lambda=10)") & (df_reg["Dataset"] == "Raw (281d)")
    ]["Test_R2"].max()
    assert ridge_best >= 0.85

    df_clu = evaluate_clustering_suite(dr["X_pca"], y.values, random_state=42)
    assert len(df_clu) == 3
    km_row = df_clu[df_clu["Algorithm"] == "K-Means (k=4)"].iloc[0]
    assert km_row["Clusters"] == 4
    assert km_row["Eta_Squared"] >= 0.35

    df_cls, pca94_var = evaluate_classification_suite(X_df.values, tiers.values, random_state=42)
    assert 0.95 <= pca94_var <= 0.98
    best_acc = df_cls["Test_Acc"].max()
    assert best_acc >= 0.75
    # PCA decorrelation boosts Gaussian Naive Bayes significantly over raw correlated one-hot features
    gnb_raw = df_cls[
        (df_cls["Model"] == "Gaussian Naive Bayes") & (df_cls["Dataset"] == "Raw (281d)")
    ]["Test_Acc"].mean()
    gnb_pca = df_cls[
        (df_cls["Model"] == "Gaussian Naive Bayes") & (df_cls["Dataset"].str.startswith("PCA"))
    ]["Test_Acc"].mean()
    assert gnb_pca > gnb_raw + 0.10
