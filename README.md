<div align="center">

# 📈 Sales Demand Prediction

**From messy sales records to model-backed insights**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)

</div>

---

## 🎯 Overview

An end-to-end data science pipeline that cleans sales data, explores it, runs statistical tests and predicts units sold.

> **Note:** This is a practice project using **synthetic data**. It does not contain any company data or code.

## ✨ Features

- 🧹 **Cleaning:** duplicates, inconsistent labels, invalid prices and outliers
- 🔍 **EDA:** summary statistics, trends and correlations
- 🧪 **Statistics:** one-way ANOVA and Welch's t-test
- 🤖 **Modelling:** Linear Regression vs Random Forest with 5-fold cross-validation
- 🛡️ **Leakage-safe:** imputation and scaling are fitted on training data only

## 🔄 Workflow

```mermaid
flowchart LR
    A[Raw data] --> B[Cleaning] --> C[EDA and tests] --> D[Modelling] --> E[Report]
```

## 📊 Results

| Model | CV R² | Test R² | MAE | RMSE |
|---|---|---|---|---|
| **Linear Regression** ✅ | 0.792 | 0.742 | 7.56 | 10.26 |
| Random Forest | 0.762 | 0.741 | 7.76 | 10.29 |

### 💡 Key insights (synthetic data)

- **Strongest drivers:** unit price, marketing spend and discount
- **Top category:** Grocery
- **Peak month:** October
- **Discounted orders:** about 12.6 more units on average than full-price orders

## 🖼️ Visuals

| Monthly trend | Feature importance |
|---|---|
| ![Monthly trend](outputs/figures/monthly_trend.png) | ![Feature importance](outputs/figures/feature_importance.png) |

## 🚀 Quick Start

```bash
git clone https://github.com/Riyaz077/Intrainz-Sales-Demand-Prediction.git
cd Intrainz-Sales-Demand-Prediction
python -m venv .venv
.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python main.py
python -m pytest
```

## 📁 Structure

```text
├── data/            # raw and cleaned CSV files
├── outputs/         # report, metrics and figures
├── src/
│   ├── generate_data.py
│   ├── cleaning.py
│   ├── eda.py
│   ├── model.py
│   └── config.py
├── tests/
├── main.py
└── requirements.txt
```

## 👤 Author

**Riyaz** · [@Riyaz077](https://github.com/Riyaz077)

<div align="center">

⭐ Star this repo if you found it useful

</div>
