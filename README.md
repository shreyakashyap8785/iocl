# ⛽ Petroleum Sector Analytics
## Consumption Forecasting & Pipeline Predictive Maintenance

A comprehensive ML-powered analytics platform for the Indian petroleum sector combining **consumption trend forecasting** and **pipeline failure prediction** into a single interactive dashboard.

---

## 🚀 Features

### Module A — Consumption Trend Prediction
- **6 ML Models**: Linear Regression, Random Forest, Gradient Boosting, XGBoost, ARIMA, Holt-Winters
- **Hyperparameter Tuning**: GridSearchCV with TimeSeriesSplit cross-validation
- **Future Forecasting**: Predict 6-24 months ahead with confidence bands
- **12 Petroleum Products**: ATF, Bitumen, Diesel, LPG, MS, Naphtha, and more

### Module B — Pipeline Failure Prediction
- **7 Classification Models**: Logistic Regression, Random Forest, Gradient Boosting, XGBoost, LightGBM, SVM, KNN
- **SMOTE Oversampling**: Handles class imbalance for Normal/Moderate/Critical conditions
- **17 Engineered Features**: Including stress factor, corrosion rate, thickness ratio
- **Live Prediction**: Enter pipeline parameters → get real-time condition prediction

### Interactive Dashboard (5 Pages)
1. **Dashboard Overview** — KPIs, consumption charts, pipeline condition distribution
2. **Exploratory Data Analysis** — Trends, seasonal patterns, correlations, distributions
3. **Consumption Forecasting** — Model comparison, actual vs predicted, future forecasts
4. **Pipeline Prediction** — Confusion matrices, feature importance, live prediction panel
5. **Model Comparison** — Radar charts, heatmaps, cross-model benchmarks

---

## 📊 Datasets

| Dataset | Source | Records | Features |
|---------|--------|---------|----------|
| Petroleum Consumption | AIKosh (indiaai.gov.in) | 492 | Month, Year, Product, Quantity |
| Pipeline Thickness Loss | Kaggle | 1,000 | Pipe Size, Thickness, Pressure, Temperature, Corrosion, Condition |

---

## 🛠️ Tech Stack

- **Python** 3.9+ | **Pandas** | **NumPy**
- **scikit-learn** | **XGBoost** | **LightGBM** | **statsmodels** | **pmdarima**
- **imbalanced-learn** (SMOTE)
- **Streamlit** | **Plotly** | **Matplotlib** | **Seaborn**

---

## ⚡ Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train consumption models (Module A)
python module_a_consumption.py

# 3. Train pipeline models (Module B)
python module_b_pipeline.py

# 4. Launch dashboard
streamlit run app.py
```

---

## 📁 Project Structure

```
IOCL PROJECT/
├── productconsumption.csv              # Dataset 1
├── market_pipe_thickness_loss_dataset.csv  # Dataset 2
├── data_preprocessing.py               # Data cleaning & feature engineering
├── module_a_consumption.py             # Consumption forecasting (6 models)
├── module_b_pipeline.py                # Pipeline prediction (7 models)
├── app.py                              # Streamlit dashboard
├── requirements.txt                    # Dependencies
├── models/                             # Saved trained models
│   ├── consumption_results.pkl
│   ├── consumption_model_summary.csv
│   ├── pipeline_results.pkl
│   └── pipeline_model_summary.csv
├── assets/
│   └── style.css                       # Custom dark-theme CSS
└── README.md
```

---

## 📈 Model Evaluation Metrics

### Consumption (Regression)
- MAE, RMSE, R², MAPE

### Pipeline (Classification)
- Accuracy, Precision, Recall, F1-Score, ROC-AUC
- Confusion Matrix, Classification Report
