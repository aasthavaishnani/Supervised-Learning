# Predictive Insight Engine: Real Estate House Price Prediction

An end-to-end **Supervised Machine Learning** and **Optimization** project developed to estimate residential property prices (`house_price_inr`) across 4,200 real estate records. Acting from the perspective of a Junior Data Scientist at a real estate analytics firm, this project implements, evaluates, and compares linear regression variants, polynomial models, and custom gradient descent optimizers built from scratch, alongside a thorough bias–variance and overfitting/underfitting analysis.

---

## Table of Contents
1. [Project Overview & Problem Statement](#project-overview--problem-statement)
2. [Repository Structure](#repository-structure)
3. [Dataset Description](#dataset-description)
4. [Methodology & Workflow](#methodology--workflow)
5. [Models & Optimization Techniques Implemented](#models--optimization-techniques-implemented)
6. [Evaluation Metrics & Diagnostic Insights](#evaluation-metrics--diagnostic-insights)
7. [Tech Stack](#tech-stack)
8. [How to Run the Project](#how-to-run-the-project)
9. [Video Walkthrough & Submission Links](#video-walkthrough--submission-links)

---

## Project Overview & Problem Statement

Accurate property valuation is essential for real estate pricing, buyer advisory, and market forecasting. Relying on a single metric such as floor area often misses critical pricing drivers like neighborhood quality, distance to the city center, property age, and amenities.

**Key Objectives:**
* Build baseline and multi-feature regression models to predict `house_price_inr`.
* Validate core linear regression assumptions (linearity, homoscedasticity, and normality of residuals).
* Compare linear vs. non-linear (polynomial) regression behavior across training and testing datasets.
* Implement **Batch**, **Stochastic (SGD)**, and **Mini-Batch Gradient Descent** from scratch to understand optimization dynamics.
* Diagnose **bias–variance trade-off**, **underfitting**, and **overfitting** to recommend the optimal model for business deployment.

---

## Repository Structure

```text
Predictive-Insight-Engine/
│
├── Predictive_Insight_Engine.ipynb         # Main Jupyter Notebook (Parts A–I with code, plots & interpretations)
├── RealEstate_HousePrice_Dataset_4200.csv  # Dataset containing 4,200 real estate property records
├── Part_A_Theory_Concepts.pdf              # Conceptual theory document covering supervised learning & diagnostics
├── screenshots/                            # Key output charts, regression lines, residual plots & comparison tables
└── README.md                               # Comprehensive project documentation
```

---

## Dataset Description

The dataset (`RealEstate_HousePrice_Dataset_4200.csv`) consists of **4,200 property listings** and **12 columns**, split into **80% training data (3,360 samples)** and **20% testing data (840 samples)** using `random_state=42`.

| Column Name | Variable Role | Data Type | Description |
| :--- | :--- | :--- | :--- |
| `house_id` | Identifier (Excluded) | Integer/ID | Unique record identifier; excluded from model training |
| `area_sqft` | Independent Feature ($X_1$) | Numeric | Total built-up living area of the house in square feet |
| `bedrooms` | Independent Feature ($X_2$) | Integer | Total number of bedrooms in the property |
| `bathrooms` | Independent Feature ($X_3$) | Integer | Total number of bathrooms in the property |
| `location_score` | Independent Feature ($X_4$) | Numeric | Neighborhood desirability and infrastructure quality score |
| `age_years` | Independent Feature ($X_5$) | Numeric | Age of the property in years since construction |
| `distance_city_km` | Independent Feature ($X_6$) | Numeric | Distance from the property to the city center in kilometers |
| `lot_size_sqft` | Independent Feature ($X_7$) | Numeric | Total land/plot area in square feet |
| `has_garage` | Independent Feature ($X_8$) | Binary (0/1) | Indicates whether the property includes a garage |
| `has_pool` | Independent Feature ($X_9$) | Binary (0/1) | Indicates whether the property includes a swimming pool |
| `renovation_years_ago` | Independent Feature ($X_{10}$) | Numeric | Years elapsed since the last major renovation |
| `house_price_inr` | **Target Variable ($y$)** | Numeric | Market sale price of the house in Indian Rupees (INR) |

---

## Methodology & Workflow

| Project Stage | Focus Area | Key Activities & Deliverables |
| :--- | :--- | :--- |
| **Part A** | Conceptual Foundations | Supervised learning, regression vs. classification, assumptions, bias–variance trade-off, overfitting/underfitting |
| **Part B** | Data Preparation & EDA | Feature/target separation, missing value checks, scatter plots, correlation heatmap, 80/20 train-test split |
| **Part C** | Simple Linear Regression | Single-feature baseline (`area_sqft`), regression line plot, slope/intercept interpretation, residual assumption plots |
| **Part D** | Model Evaluation Metrics | Computation and interpretation of MAE, MSE, RMSE, $R^2$ Score, and Adjusted $R^2$ Score |
| **Part E** | Multiple Linear Regression | Full 10-feature regression model, coefficient analysis, performance comparison against Simple Linear Regression |
| **Part F** | Polynomial Regression | Degree 2 and Degree 3 feature expansion with standardization, visual/numerical comparison, overfitting check |
| **Part G** | Gradient Descent (Scratch) | Custom NumPy implementations of Batch GD, SGD, and Mini-Batch GD with convergence and runtime analysis |
| **Part H** | Bias–Variance Diagnostics | Train vs. test error gap analysis across model complexities to identify optimal generalization |
| **Part I** | Final Reporting | Consolidated comparison table, business interpretation, and final model recommendation |

---

## Models & Optimization Techniques Implemented

### 1. Regression Models Compared

| Model Variant | Feature Count | Complexity Level | Bias–Variance Behavior | Key Observation |
| :--- | :--- | :--- | :--- | :--- |
| **Simple Linear Regression** | 1 (`area_sqft`) | Low | High Bias / Low Variance | **Underfits** the data; ignores location, room counts, distance, and amenities |
| **Multiple Linear Regression** | 10 (All relevant features) | Moderate | **Balanced Bias & Variance** | Captures primary linear pricing drivers cleanly with strong test generalization |
| **Polynomial Regression (Degree 2)** | 65 (Quadratic & interaction terms) | Moderate–High | Low Bias / Controlled Variance | Captures mild non-linear feature interactions while maintaining solid test accuracy |
| **Polynomial Regression (Degree 3)** | 285 (Cubic & interaction terms) | High | Very Low Bias / Higher Variance | Introduces high feature dimensionality and increased risk of **overfitting** to training noise |

### 2. Custom Gradient Descent Optimizers (Built from Scratch)

All three gradient descent algorithms were implemented in pure Python/NumPy using standardized features and targets (`StandardScaler`) to ensure numerical stability:

| Optimizer | Update Strategy | Convergence Behavior | Execution & Practical Trade-Off |
| :--- | :--- | :--- | :--- |
| **Batch Gradient Descent** | Computes gradient over all 3,360 training samples per update | Smooth, deterministic, monotonic loss reduction | Stable updates, though each iteration requires a full pass over the dataset |
| **Stochastic Gradient Descent (SGD)** | Updates weights after every single training sample | Fast initial drop with noticeable epoch-to-epoch noise | Oscillates near the minimum; higher Python loop overhead per epoch |
| **Mini-Batch Gradient Descent** | Updates weights on shuffled mini-batches (`batch_size = 64`) | Smooth, fast, and reliable convergence | Best practical balance between computational speed and gradient stability |

---

## Evaluation Metrics & Diagnostic Insights

Models were evaluated across five standard regression metrics on both training and unseen testing sets:

* **MAE (Mean Absolute Error):** Measures average prediction error in INR without over-penalizing outliers.
* **MSE (Mean Squared Error):** Penalizes larger prediction errors quadratically during optimization.
* **RMSE (Root Mean Squared Error):** Expresses standard error magnitude directly in **INR**, making it directly interpretable for business pricing decisions.
* **$R^2$ Score:** Measures the proportion of total variance in `house_price_inr` explained by the model.
* **Adjusted $R^2$ Score:** Penalizes unnecessary feature additions ($p$), ensuring higher complexity is rewarded only when it genuinely improves predictive power.

**Business Takeaway:**
Real estate valuation requires combining **structural size** (`area_sqft`, `bedrooms`, `bathrooms`, `lot_size_sqft`) with **locational and condition factors** (`location_score`, `distance_city_km`, `age_years`, `renovation_years_ago`, `has_garage`, `has_pool`). **Multiple Linear Regression** provides the most reliable, interpretable, and well-generalized pricing model for production use without the overfitting overhead of high-degree polynomials.

---

## Tech Stack

* **Language:** Python 3
* **Data Manipulation & Numerics:** `pandas`, `numpy`
* **Visualization:** `matplotlib`, `seaborn`
* **Machine Learning & Statistics:** `scikit-learn`, `scipy`
* **Environment:** VS Code / Jupyter Notebook

---

## How to Run the Project

1. **Clone the Repository:**
   ```bash
   git clone [https://github.com/aasthavaishnani/Predictive-Insight-Engine.git](https://github.com/aasthavaishnani/Predictive-Insight-Engine.git)
   cd Predictive-Insight-Engine
   ```
2. **Install Required Libraries:**
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn scipy
   ```
3. **Execute the Notebook:**
   * Open `Predictive_Insight_Engine.ipynb` in **VS Code** or **Jupyter Notebook**.
   * Verify that `RealEstate_HousePrice_Dataset_4200.csv` is located in the same root folder.
   * Select **Kernel -> Restart & Run All** to execute all cells cleanly from top to bottom.

---

## Video Walkthrough & Submission Links

* **Recorded Explanation Video (Face + Screen):** https://drive.google.com/drive/folders/1hozNOFmGDNix7JUAB6Xof2yEW-Qq9xEN
