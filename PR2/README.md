# 🏠 Advanced Regression: House Price Prediction

This project covers **regularization techniques**, **cross-validation strategies**, and **tree-based regression models** to predict real estate prices (`house_price_inr`) using a dataset of 3,800 property records.

---

## 📌 Project Overview

- **Part A:** Conceptual Foundation (Theory on Regularization, Cross-Validation & Tree-based models)
- **Part B:** Dataset Understanding & Preparation (Feature engineering, 80/20 split, Scaling pipeline)
- **Part C:** Regularized Linear Models (Ridge L2 & Lasso L1 with 5-Fold CV tuning)
- **Part D:** Cross-Validation Strategies (K-Fold, Stratified K-Fold, Time Series Split, LOOCV)
- **Part E:** Tree-Based Regression Models (Unpruned Decision Tree, Tuned Decision Tree, Random Forest)

---

## 📊 Dataset Details

- **File:** `Advanced_Regression_HousePrice_Dataset_3800.xlsx`
- **Sheet Name:** `Advanced_Regression_HousePrice_`
- **Shape:** `3800 rows × 14 columns`
- **Missing Values:** `0`
- **Target Variable:** `house_price_inr`
- **Engineered Features:** `sale_year`, `sale_month` (extracted from `sale_date`, sorted chronologically)
- **Features Used (11):**
  `area_sqft`, `bedrooms`, `bathrooms`, `location_score`, `property_age`, `distance_city_km`, `near_school`, `near_metro`, `crime_rate_index`, `sale_year`, `sale_month`
- **Dropped Columns:** `property_id`, `sale_date`, `house_price_inr`
- **Train-Test Split:** 80% Train (`3040` rows) / 20% Test (`760` rows) with `random_state=42`

---

## 🧠 Part A: Key Theory Covered

1. **Regularization:** Adds a penalty term to the loss function to discourage large weights and prevent overfitting.
2. **Ridge (L2) vs Lasso (L1):**
   - **Ridge (L2)** penalizes the sum of squared coefficients (shrinks weights close to zero).
   - **Lasso (L1)** penalizes the sum of absolute coefficients (can shrink weights to exact zero for feature selection).
3. **Cross-Validation Techniques:** K-Fold, Stratified K-Fold (with target binning for regression), Leave-One-Out (LOOCV), and Time Series Split.
4. **Feature Scaling in Trees:** Tree-based models split using threshold conditions (`feature <= value`), so monotonic scaling does not change the order of values or split points.

---

## 📈 Results & Model Comparison

### 1. Regularized Linear Models (Part C)
Tuned using `RidgeCV` and `LassoCV` with 5-Fold Cross-Validation (`alphas = np.logspace(-2, 5, 60)`) inside a `Pipeline` with `StandardScaler`.

| Model | Best Alpha | Train RMSE | Test RMSE | Test MAE | Test R² |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Ridge (L2)** | `1.7957` | `2,478,729` | `2,550,845` | `1,956,183` | `0.9152` |
| **Lasso (L1)** | `6509.6752` | `2,478,788` | `2,550,991` | `1,955,849` | `0.9152` |

- **Key Takeaways:** Both models achieve ~`0.915` R². `area_sqft` and `location_score` have the strongest positive coefficients, while `property_age` and `crime_rate_index` negatively affect house prices.

### 2. Cross-Validation Strategies (Part D)
Evaluated using `Ridge(alpha=1.7957)`:

| Strategy | Mean RMSE (INR) | Std RMSE (INR) |
| :--- | :---: | :---: |
| **K-Fold (5-split)** | `2,498,780` | `64,068` |
| **Stratified K-Fold (5-split, 10 bins)** | `2,502,370` | `95,322` |
| **Time Series Split (5-split)** | `2,504,804` | `74,745` |
| **LOOCV (random 300-row sample)** | `1,982,965` | `1,764,781` |

- **Key Takeaways:** K-Fold, Stratified K-Fold, and Time Series Split all show consistent RMSE (~`2.50M` INR) with low variance. Time Series Split provides the most realistic validation for time-ordered sales data.

### 3. Tree-Based Regression Models (Part E)

| Model | Train RMSE | Test RMSE | Test MAE | Test R² | 5-Fold CV RMSE Mean | 5-Fold CV RMSE Std |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Decision Tree (Unpruned)** | `0` | `3,148,868` | `2,374,283` | `0.8708` | `3,371,466` | `130,700` |
| **Decision Tree (Tuned)** | `2,093,374` | `2,615,482` | `1,980,192` | `0.9109` | `2,724,983` | `110,806` |
| **Random Forest (Ensemble)** | `1,589,204` | `2,327,189` | `1,737,623` | `0.9295` | `2,357,192` | `94,136` |

- **Top Feature Importances (Random Forest):**
  1. `area_sqft` — `0.7623`
  2. `location_score` — `0.2080`
  3. `property_age` — `0.0083`
  4. `distance_city_km` — `0.0057`
  5. `crime_rate_index` — `0.0048`

---

## 🛠️ Tech Stack

- **Language:** Python
- **Environment:** VS Code
- **Libraries:** `numpy`, `pandas`, `matplotlib`, `scikit-learn`

---

## 🚀 How to Run

1. Clone this repository.
2. Place `Advanced_Regression_HousePrice_Dataset_3800.xlsx` in the project directory.
3. Install dependencies:
   ```bash
   pip install numpy pandas matplotlib scikit-learn openpyxl
