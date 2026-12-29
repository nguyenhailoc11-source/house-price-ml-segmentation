"""
End-to-end reproducible CLI benchmark runner for House Price Prediction
and Real Estate Market Segmentation (Ames Housing — 1,460 records, 79 features).
"""

from src.preprocessing import (
    PRICE_TIER_NAMES,
    apply_dimensionality_reduction,
    create_price_tiers,
    load_and_preprocess,
)
from src.models import (
    evaluate_classification_suite,
    evaluate_clustering_suite,
    evaluate_regression_suite,
)


def main() -> None:
    print("=" * 84)
    print("STAGE 1: DATA PREPROCESSING & DIMENSIONALITY REDUCTION")
    print("=" * 84)
    X_df, y_series, stats = load_and_preprocess("data/train.csv")
    for k, v in stats.items():
        print(f"  {k:<22}: {v}")

    dr = apply_dimensionality_reduction(X_df, n_components=50, random_state=42)
    print(f"  PCA (50d) Variance    : {dr['pca_variance_retained'] * 100:.2f}%")
    print(f"  SVD (50d) Variance    : {dr['svd_variance_retained'] * 100:.2f}%")

    X_raw = X_df.values
    X_pca = dr["X_pca"]
    y_val = y_series.values

    print("\n" + "=" * 84)
    print("STAGE 2: REGRESSION MODELS (RAW 281D vs. PCA 50D)")
    print("=" * 84)
    df_reg = evaluate_regression_suite(X_raw, X_pca, y_val, random_state=42)
    print(df_reg.to_string(index=False))

    print("\n" + "=" * 84)
    print("STAGE 3: UNSUPERVISED MARKET CLUSTERING (TOP-10 PCA SUBSPACE)")
    print("=" * 84)
    df_clu = evaluate_clustering_suite(X_pca, y_val, random_state=42)
    print(df_clu.to_string(index=False))

    print("\n" + "=" * 84)
    print("STAGE 4: 4-TIER MARKET SEGMENTATION & CLASSIFICATION")
    print("=" * 84)
    y_tiers = create_price_tiers(y_series)
    counts = y_tiers.value_counts().sort_index()
    for tier_id, cnt in counts.items():
        print(f"  Tier {tier_id} — {PRICE_TIER_NAMES[tier_id]:<28}: {cnt} homes")

    df_cls, pca94_var = evaluate_classification_suite(X_raw, y_tiers.values, random_state=42)
    print(f"\n  PCA 1/3 (94d) Explained Variance Retained: {pca94_var * 100:.2f}%\n")
    print(df_cls.to_string(index=False))


if __name__ == "__main__":
    main()
