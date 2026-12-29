# House Price Prediction and Real Estate Market Segmentation

[![ML Pipeline QA](https://github.com/nguyenhailoc11-source/house-price-ml-segmentation/actions/workflows/ci.yml/badge.svg)](https://github.com/nguyenhailoc11-source/house-price-ml-segmentation/actions/workflows/ci.yml)
[![Open In Colab — Module 01](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nguyenhailoc11-source/house-price-ml-segmentation/blob/main/notebooks/01_Preprocessing_and_Dimensionality_Reduction.ipynb)
![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML%20Pipeline-F7931E?logo=scikitlearn&logoColor=white)

An end-to-end **Machine Learning & Market Segmentation** study on the Ames Housing dataset (**1,460 housing records across 79 raw features**), investigating domain-aware preprocessing, dimensionality reduction (**PCA vs. TruncatedSVD**), regularized **Regression**, unsupervised **Clustering**, and **4-Tier Market Classification**. Developed for the *Machine Learning* coursework at **VNU University of Science (VNU-HUS)**.

---

## Interactive Educational Notebooks (Google Colab)

Designed as a modular, step-by-step learning curriculum—click any badge to launch directly in Google Colab:

| Module | Topic & Pedagogical Focus | Colab Notebook |
| :--- | :--- | :--- |
| **Module 01** | **6-Group Missing-Value Imputation, One-Hot Encoding (`79 → 281`) & PCA vs. TruncatedSVD (`~89%` variance)** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nguyenhailoc11-source/house-price-ml-segmentation/blob/main/notebooks/01_Preprocessing_and_Dimensionality_Reduction.ipynb) |
| **Module 02** | **Multicollinearity Diagnosis, OLS vs. Ridge (`Test R² = 0.8775`), KNN & MLP Regression + Residual Analysis** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nguyenhailoc11-source/house-price-ml-segmentation/blob/main/notebooks/02_Regression_Models_and_Residuals.ipynb) |
| **Module 03** | **Unsupervised Market Segmentation (`K-Means`, `GMM`, `DBSCAN`) & 4-Tier Price Classification (`77.74%` Acc)** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nguyenhailoc11-source/house-price-ml-segmentation/blob/main/notebooks/03_Market_Clustering_and_4Tier_Classification.ipynb) |

---

## 1. Domain-Aware Data Engineering (`1,460 × 79 → 1,460 × 281`)

Raw tabular housing data contains **7,829 missing entries** across structural, spatial, and categorical attributes. Instead of naive row dropping or uniform mean filling, the pipeline resolves missingness through **6 semantic feature groups**:

1. **Structural Absence Categoricals (`'None'`)**: `PoolQC`, `MiscFeature`, `Alley`, `Fence`, `FireplaceQu`, `Garage*`, `Bsmt*`, `MasVnrType` (where `NA` denotes physical absence of a pool, alley, basement, or garage).
2. **Structural Absence Numericals (`0`)**: `GarageYrBlt`, `GarageArea`, `GarageCars`, `BsmtFinSF*`, `TotalBsmtSF`, `MasVnrArea`.
3. **Spatial Group Median (`LotFrontage`)**: Imputed using the median street frontage within each `Neighborhood`.
4. **Low-Missingness Categoricals (`Mode`)**: `MSZoning`, `Electrical`, `KitchenQual`, `Exterior1st/2nd`, `SaleType`.
5. **Domain Default (`Functional → 'Typ'`)**: Per dataset documentation, missing functionality indicates typical home condition.
6. **Zero-Variance Feature Removal (`Utilities`)**: Dropped due to extreme skew (`1,459 AllPub` vs. `1 NoSeWa`).

After casting nominal integer codes (`MSSubClass`, `MoSold`), standardizing the **34 continuous numerical features** ($z = (x - \mu)/\sigma$), and applying `pd.get_dummies(drop_first=True)`, the clean design matrix has shape **`1,460 × 281`** with **0 missing values**.

---

## 2. Dimensionality Reduction: PCA vs. TruncatedSVD

![PCA vs TruncatedSVD](./assets/pca_vs_svd_variance.svg)

- Projecting `281 → 50` components preserves **`88.98%`** of total variance under **PCA** and **`88.77%`** under **TruncatedSVD**.
- **Why PCA outperforms TruncatedSVD for target interpretability**: Mean-centering allows **`PC1`** (`16.91%` variance) to align strongly with `SalePrice` (**Pearson $r = 0.86$**), whereas uncentered `SVD1` absorbs the constant binary indicator offset ($r = 0.05$).

---

## 3. Supervised House Price Regression

![Regression Benchmark](./assets/regression_r2_comparison.svg)

| Model | Feature Space | Best Split | Train $R^2$ | Test $R^2$ | Test RMSE (USD) | Key Diagnostic |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Ridge Regression ($\lambda = 10$)** | **Raw (`281d`)** | **7:3** | **0.8951** | **0.8775** | **$29,238.77** | **Peak generalization; L2 penalty tames multicollinearity** |
| **MLP Regressor (Regularized)** | Raw (`281d`) | 6:4 / 7:3 | 0.8770 | 0.8470 | $32,670.17 | Early stopping prevents neural overfitting |
| **OLS Linear Regression** | PCA (`50d`) | 7:3 | 0.8184 | 0.8466 | $32,717.55 | Orthogonal PCs cure raw-feature ill-conditioning |
| **KNN Regression ($K = 5$)** | PCA (`50d`) | 4:1 | 0.8295 | 0.8103 | — | Stable non-parametric baseline |
| **OLS Linear Regression** | Raw (`281d`) | 7:3 | 0.9418 | -0.1587 | $89,918.73 | Severe multicollinearity overfitting without regularization |

---

## 4. Market Segmentation (Clustering) & 4-Tier Price Classification

![Market Segmentation and Classification](./assets/segmentation_and_classification.svg)

### A. Unsupervised Market Segmentation (Top-10 PCA Subspace: `1,460 × 10`)
- **K-Means ($k = 4$)**: Achieves optimal partition interpretability (`Silhouette = 0.2335`, `Davies-Bouldin = 1.5791`), separating homes into 4 distinct price regimes (`$103.3k`, `$133.1k`, `$233.8k`, `$235.6k` mean `SalePrice`) and explaining **44.18% of price variance** ($\eta^2 = 0.4418$, ANOVA $F = 384.13, p < 0.0001$) without seeing price labels.
- **DBSCAN ($\text{eps} = 4.3766, \text{min\_samples} = 10$)**: Isolates **27 anomalous/luxury properties (`1.85%` noise)** with `Silhouette = 0.2920`.

### B. Balanced 4-Tier Price Classification (`SalePrice` → `PriceClass`)
Partitioning `SalePrice` at **`$130,000`**, **`$163,500`**, and **`$214,000`** yields 4 balanced market tiers (`365 / 367 / 361 / 367` samples, min/max balance ratio `0.9837`):

| Classifier | Feature Space | Split | Test Accuracy | Test Macro F1 | Pedagogical Takeaway |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Multinomial Logistic Regression** | **Raw (`281d`)** | **8:2** | **77.74%** | **0.7780** | **Best overall multi-tier boundary learning** |
| **Multinomial Logistic Regression** | PCA 1/3 (`94d`, `96.37%` var) | 7:3 | 76.48% | 0.7654 | Compresses dimensions by $3\times$ with `< 1.3%` accuracy drop |
| **KNN Classifier ($K = 7$)** | PCA 1/3 (`94d`) | 7:3 | 73.52% | 0.7350 | Consistent distance-based classification |
| **Gaussian Naive Bayes** | Raw (`281d`) → PCA 1/3 (`94d`) | 8:2 | 48.97% → **67.47%** | 0.4426 → **0.6801** | **+18.5% jump**: orthogonal PCs satisfy NB conditional independence |

---

## 5. Repository Structure & Quickstart

```text
house-price-ml-segmentation/
├── assets/                     # Publication-style SVG benchmark & variance diagrams
├── data/
│   ├── train.csv               # 1,460 labeled Ames Housing records (79 raw features + SalePrice)
│   └── test.csv                # 1,459 unlabeled test records
├── notebooks/                  # 3 Google-Colab-ready instructional Jupyter Notebooks
├── src/
│   ├── preprocessing.py        # 6-group imputation, scaling, One-Hot (281d), PCA & SVD
│   └── models.py               # Regression, Clustering, and 4-Tier Classification suite
├── tests/
│   └── test_pipeline.py        # Automated pytest verification of shapes, variance & metrics
├── run_experiments.py          # Single-command CLI reproduction of all experimental tables
└── requirements.txt
```

```bash
pip install -r requirements.txt

# Reproduce all 4 experimental stages in the terminal
python run_experiments.py

# Run automated QA test suite
pytest -v
```

---

## Authors & Supervision

Conducted at the *Faculty of Mathematics, Mechanics and Informatics — VNU University of Science (VNU-HUS)*:
- **Team Members**: Tran Quang Vu, **Nguyen Hai Loc**, Tran Manh Toan
- **Supervisor**: Cao Van Chung
