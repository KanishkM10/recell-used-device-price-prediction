# 📱 ReCell — Used Device Price Prediction using Linear Regression

> A complete supervised machine learning pipeline built in **Python (Jupyter Notebook)** to predict the resale price of used phones and tablets using **Linear Regression**. Submitted as part of the PGDM programme at MILE Education (Batch 2025–27).

---

## 🗂️ Project Overview

The global used and refurbished device market was projected by IDC to be worth **$52.7 billion by 2023**, driven by growing consumer demand for affordable smartphones and environmental sustainability. **ReCell**, a startup in this space, needs a reliable pricing model to set competitive and data-driven trade-in quotes.

This notebook builds a Linear Regression model on a dataset of **3,454 used devices** across multiple brands, OS types, and hardware specifications — delivering a validated, interpretable pricing engine with actionable business insights.

---

## 📋 Dataset

| Attribute | Detail |
|-----------|--------|
| **File** | `used_device_data.csv` |
| **Rows** | 3,454 devices |
| **Columns** | 15 (11 numerical, 4 categorical) |
| **Target Variable** | `used_price` (resale price in Euros) |
| **Key Features** | `new_price`, `brand_name`, `os`, `ram`, `internal_memory`, `battery`, `screen_size`, `selfie_camera_mp`, `main_camera_mp`, `weight`, `days_used`, `4g`, `5g` |

---

## 🧱 Notebook Structure

### 📦 Data Overview & Sanity Checks
- Shape confirmed: **3,454 rows × 15 columns**
- 11 numerical (9 float, 2 integer), 4 categorical columns
- **No duplicate rows** found (0.0% duplication rate)
- **Missing values:** `main_camera_mp` has the highest share at 5.18%; several other columns also have partial missingness
- Extended summary table built with skewness, range, IQR, and variance for all continuous columns

**Distribution findings:**
- `screen_size`: moderately right-skewed (skew = 1.02)
- `battery`: moderately right-skewed (skew = 1.33)
- `weight`: strongly right-skewed (skew = 3.23)
- `new_price` and `used_price`: strongly right-skewed (skew = 3.81 and 2.31 respectively)
- `days_used`: approximately symmetric (skew = -0.34)

**Outlier findings (IQR method):**
- `screen_size`: outliers on both whiskers (below ~10, above ~18)
- `battery`: upper whisker outliers above ~6,400 mAh
- `weight`: outliers on both whiskers (below ~50g, above ~240g)
- `new_price` and `used_price`: upper whisker outliers only
- `days_used`: no outliers

---

### 🔍 Exploratory Data Analysis (EDA) — 7 Business Questions

**Q1. What does the distribution of used device prices look like?**
Distribution is right-skewed — most used phones sell at lower price points, with a thin premium tail for flagship devices.

**Q2. What percentage of the used device market is dominated by Android?**
Android accounts for approximately **93.1%** of all devices in the dataset.

**Q3. How does RAM vary with brand?**
Clear tier-based variation — premium brands like OnePlus and Google lead with highest median RAM; budget brands like Celkon and Micromax occupy the lower end. Visualised as a boxplot by brand.

**Q4. How does weight vary for devices with large batteries (>4,500 mAh)?**
Tablets with large batteries are significantly heavier than phones (median >400g vs ~200g for phones). Visualised as a boxplot split by device type.

**Q5. How many phones and tablets are available across brands with screen size >6 inches?**
Phones dominate large-screen availability across brands. Huawei leads in large-screen phones (~90 models); Samsung leads in large-screen tablets (~54 models).

**Q6. What is the distribution of budget devices offering >8MP selfie cameras across brands?**
High-resolution selfie cameras are now largely commoditised — most brands concentrate such features in the Budget segment rather than reserving them for Premium. Visualised as a 100% stacked bar chart.

**Q7. Which attributes are most correlated with used device price?**

| Feature | Correlation with `used_price` |
|---------|-------------------------------|
| `new_price` | **+0.81** (strongest) |
| `selfie_camera_mp` | +0.61 |
| `battery` | +0.55 |
| `days_used` | -0.39 (negative) |

Visualised as a correlation heatmap across all numerical features.

---

### 🛠️ Data Preprocessing

1. **Anomaly fix:** `4g` and `5g` columns converted from `'yes'/'no'` strings to `True/False` boolean
2. **Missing value treatment:**
   - Continuous columns → **KNNImputer**
   - Categorical columns → **Mode imputation**
3. **Outlier treatment:** Winsorization (IQR-based capping) applied to all continuous predictor columns (target variable excluded)
4. **Duplicate removal:** No duplicates found; `drop_duplicates()` applied as standard practice
5. **Encoding:**
   - **One-Hot Encoding** (`pd.get_dummies`) for all categorical columns with string values
   - `brand_name` dropped (34 unique values — too high cardinality for encoding)
6. **Post-preprocessing EDA:** Distributions and correlations re-verified on the cleaned dataset

---

### 📐 Model Building — Linear Regression

- **Train/Test split:** 70:30
- **Training set size:** confirmed via `X_train.shape`
- **Model:** `sklearn.linear_model.LinearRegression` fit on training data
- **Intercept:** –2,342.69 Euros (theoretical predicted price when all predictors = 0)

**Top 3 Most Influential Features (by coefficient magnitude):**
1. `os_iOS`
2. `os_Others`
3. `os_Windows`

OS type — particularly iOS — is the dominant pricing signal after controlling for hardware specs.

---

### 📊 Model Performance Evaluation

| Metric | Train | Test | Assessment |
|--------|-------|------|------------|
| **R² (Explained Variance)** | ~75% | ~75% | Valid model — gap within 10% threshold |
| **RMSE** | ~27 units | ~29 units | Stable, small train-test gap |
| **MAPE** | ~24% | ~24% | Good generalisation, no overfitting |

---

### ✅ Linear Regression Assumptions Validated

1. **Normality of Residuals:** Residuals follow an approximately normal distribution with extended tails (visualised via distplot)
2. **Homoscedasticity:** No systematic pattern between predictions and residuals (visualised via scatter plot) — errors are homoscedastic

Both assumptions confirmed — statistical inferences from the model are valid.

---

### 💡 Actionable Insights

1. **Primary Value Driver:** `new_price` (correlation = 0.81) is the strongest predictor — luxury devices retain higher absolute resale value
2. **The 5G Premium:** 5G-connected devices command significantly higher prices and depreciate more slowly than 4G models
3. **Hardware Longevity:** Higher RAM (6GB+) and internal memory are top value drivers as they keep devices viable for future software updates
4. **Camera & Battery Impact:** Larger battery capacities and higher selfie camera MP counts directly correlate with higher market demand and pricing
5. **Usage Decay:** A sharp non-linear price drop occurs in the first year of usage, stabilising as the device ages

---

### 📌 Recommendations

1. **Dynamic Pricing Engine:** Deploy this Linear Regression model to deliver instant, data-driven trade-in quotes to customers
2. **Inventory Optimisation:** Prioritise acquisition of 5G-ready and high-spec devices to minimise inventory rot
3. **Strategic Marketing:** Target budget users with "low days used" messaging; target power users with RAM and storage specs
4. **Quality Assurance:** Implement a "Certified Battery Health" programme to address the top consumer concern around used devices
5. **Risk Management:** Use the model's depreciation coefficients to set forward trade-in prices and protect profit margins against market volatility

---

## 🛠️ Tech Stack

| Library | Purpose |
|---------|---------|
| `pandas` | Data manipulation and feature engineering |
| `numpy` | Numerical operations |
| `matplotlib` | Base plotting |
| `seaborn` | Statistical visualisations (distplot, boxplot, heatmap) |
| `scikit-learn` | `LinearRegression`, `KNNImputer`, `train_test_split`, RMSE |
| `IPython.display` | Rich notebook output formatting |

**Python version:** 3.11.13 | **Environment:** Jupyter Notebook (ipykernel)

---

## 📁 File Structure

```
recell-used-device-price-prediction/
│
├── 042_Kanishk.ipynb        # Full ML pipeline notebook (158 cells)
├── used_device_data.csv     # Source dataset (3,454 used devices)
└── README.md                # Project documentation
```

> ⚠️ **Note:** The notebook reads `used_device_data.csv` in the second code cell. Place both files in the same directory before running, or update the file path accordingly.

---

## 🚀 Getting Started

### Prerequisites
```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

### Running the Notebook
```bash
# Clone the repo
git clone https://github.com/your-username/recell-used-device-price-prediction.git
cd recell-used-device-price-prediction

# Launch Jupyter
jupyter notebook 042_Kanishk.ipynb
```

Run all cells sequentially (**Kernel → Restart & Run All**) for a clean end-to-end execution.

---

## 🎓 Academic Context

This notebook was submitted as part of the **Supervised Learning — Foundations** module in the PGDM programme (Finance + Research & Business Analytics) at **MILE Education**, Batch 2025–27. It demonstrates proficiency in:
- End-to-end supervised ML pipeline construction
- Business-driven EDA with 7 structured analytical questions
- Advanced preprocessing (KNNImputer, Winsorization, One-Hot Encoding)
- Linear regression modelling, evaluation, and assumption validation
- Translating model outputs into executive-level business recommendations

---

## 👤 Author

**Kanishk**
PGDM — Finance & Business Analytics | MILE Education (Batch 2025–27)
Former Associate Data Engineer @ Celebal Technologies

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue?style=flat&logo=linkedin)](https://www.linkedin.com/in/)
[![GitHub](https://img.shields.io/badge/GitHub-Profile-black?style=flat&logo=github)](https://github.com/)

---

## 📜 License

This project is shared for **educational and portfolio purposes**. The dataset is proprietary to the MILE Education coursework and should not be redistributed.
