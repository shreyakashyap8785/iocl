"""
Module A - Consumption Trend Prediction
Petroleum Sector Analytics
Trains 6 ML/Time-Series models and compares performance per product.
"""

import pandas as pd
import numpy as np
import os
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from data_preprocessing import load_consumption_data, prepare_consumption_ml_data, get_product_list

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)


def mean_absolute_percentage_error(y_true, y_pred):
    """Calculate MAPE."""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def evaluate_model(y_true, y_pred):
    """Compute all evaluation metrics."""
    return {
        'MAE': round(mean_absolute_error(y_true, y_pred), 4),
        'RMSE': round(np.sqrt(mean_squared_error(y_true, y_pred)), 4),
        'R2': round(r2_score(y_true, y_pred), 4),
        'MAPE': round(mean_absolute_percentage_error(y_true, y_pred), 4)
    }


def train_linear_regression(X_train, y_train, X_test, y_test):
    """Train Linear Regression with different parameters."""
    best_model = None
    best_rmse = float('inf')

    for fit_intercept in [True, False]:
        model = LinearRegression(fit_intercept=fit_intercept)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        if rmse < best_rmse:
            best_rmse = rmse
            best_model = model

    y_pred = best_model.predict(X_test)
    metrics = evaluate_model(y_test, y_pred)
    return best_model, y_pred, metrics


def train_random_forest(X_train, y_train, X_test, y_test):
    """Train Random Forest Regressor with RandomizedSearch."""
    param_dist = {
        'n_estimators': [100, 200, 300],
        'max_depth': [5, 10, None],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2]
    }

    rf = RandomForestRegressor(random_state=42, n_jobs=-1)
    tscv = TimeSeriesSplit(n_splits=3)

    search = RandomizedSearchCV(
        rf, param_dist, n_iter=12, cv=tscv, scoring='neg_root_mean_squared_error',
        n_jobs=-1, verbose=0, refit=True, random_state=42
    )
    search.fit(X_train, y_train)

    best_model = search.best_estimator_
    y_pred = best_model.predict(X_test)
    metrics = evaluate_model(y_test, y_pred)
    metrics['Best_Params'] = search.best_params_

    return best_model, y_pred, metrics


def train_gradient_boosting(X_train, y_train, X_test, y_test):
    """Train Gradient Boosting Regressor with RandomizedSearch."""
    param_dist = {
        'n_estimators': [100, 200],
        'learning_rate': [0.05, 0.1],
        'max_depth': [3, 5],
        'subsample': [0.8, 1.0]
    }

    gb = GradientBoostingRegressor(random_state=42)
    tscv = TimeSeriesSplit(n_splits=3)

    search = RandomizedSearchCV(
        gb, param_dist, n_iter=10, cv=tscv, scoring='neg_root_mean_squared_error',
        n_jobs=-1, verbose=0, refit=True, random_state=42
    )
    search.fit(X_train, y_train)

    best_model = search.best_estimator_
    y_pred = best_model.predict(X_test)
    metrics = evaluate_model(y_test, y_pred)
    metrics['Best_Params'] = search.best_params_

    return best_model, y_pred, metrics


def train_xgboost(X_train, y_train, X_test, y_test):
    """Train XGBoost Regressor with RandomizedSearch."""
    param_dist = {
        'n_estimators': [100, 200],
        'learning_rate': [0.05, 0.1],
        'max_depth': [3, 5, 7],
        'subsample': [0.8, 1.0],
        'colsample_bytree': [0.8, 1.0]
    }

    xgb = XGBRegressor(random_state=42, verbosity=0, n_jobs=-1)
    tscv = TimeSeriesSplit(n_splits=3)

    search = RandomizedSearchCV(
        xgb, param_dist, n_iter=12, cv=tscv, scoring='neg_root_mean_squared_error',
        n_jobs=-1, verbose=0, refit=True, random_state=42
    )
    search.fit(X_train, y_train)

    best_model = search.best_estimator_
    y_pred = best_model.predict(X_test)
    metrics = evaluate_model(y_test, y_pred)
    metrics['Best_Params'] = search.best_params_

    return best_model, y_pred, metrics


def train_arima(product_df):
    """Train ARIMA model using pmdarima auto_arima."""
    try:
        from pmdarima import auto_arima

        ts = product_df.set_index('Date')['Quantity'].sort_index()
        ts = ts.asfreq('MS', method='ffill')

        # Split
        train_size = int(len(ts) * 0.8)
        train_ts, test_ts = ts[:train_size], ts[train_size:]

        if len(test_ts) < 2:
            return None, None, {'MAE': 999, 'RMSE': 999, 'R2': -999, 'MAPE': 999}, None, None

        # Auto ARIMA
        model = auto_arima(
            train_ts, start_p=0, start_q=0, max_p=5, max_q=5,
            seasonal=True, m=12, start_P=0, start_Q=0, max_P=3, max_Q=3,
            d=None, D=None, trace=False, error_action='ignore',
            suppress_warnings=True, stepwise=True
        )

        # Predict
        y_pred = model.predict(n_periods=len(test_ts))
        metrics = evaluate_model(test_ts.values, y_pred)

        return model, y_pred, metrics, train_ts, test_ts

    except Exception as e:
        print(f"   [!] ARIMA failed: {e}")
        return None, None, {'MAE': 999, 'RMSE': 999, 'R2': -999, 'MAPE': 999}, None, None


def train_holt_winters(product_df):
    """Train Holt-Winters Exponential Smoothing (fallback for Prophet)."""
    try:
        ts = product_df.set_index('Date')['Quantity'].sort_index()
        ts = ts.asfreq('MS', method='ffill')

        train_size = int(len(ts) * 0.8)
        train_ts, test_ts = ts[:train_size], ts[train_size:]

        if len(test_ts) < 2 or len(train_ts) < 24:
            return None, None, {'MAE': 999, 'RMSE': 999, 'R2': -999, 'MAPE': 999}, None, None

        best_model = None
        best_rmse = float('inf')

        # Try different parameter combinations
        for trend in ['add', 'mul']:
            for seasonal in ['add', 'mul']:
                for damped in [True, False]:
                    try:
                        model = ExponentialSmoothing(
                            train_ts,
                            trend=trend,
                            seasonal=seasonal,
                            seasonal_periods=12,
                            damped_trend=damped
                        ).fit(optimized=True)

                        y_pred = model.forecast(len(test_ts))
                        rmse = np.sqrt(mean_squared_error(test_ts.values, y_pred.values))

                        if rmse < best_rmse:
                            best_rmse = rmse
                            best_model = model
                    except Exception:
                        continue

        if best_model is None:
            return None, None, {'MAE': 999, 'RMSE': 999, 'R2': -999, 'MAPE': 999}, None, None

        y_pred = best_model.forecast(len(test_ts))
        metrics = evaluate_model(test_ts.values, y_pred.values)

        return best_model, y_pred.values, metrics, train_ts, test_ts

    except Exception as e:
        print(f"   [!] Holt-Winters failed: {e}")
        return None, None, {'MAE': 999, 'RMSE': 999, 'R2': -999, 'MAPE': 999}, None, None


def train_all_models_for_product(df, product_name):
    """Train all 6 models for a specific product and return results."""
    print(f"\n{'-' * 50}")
    print(f"  Training models for: {product_name}")
    print(f"{'-' * 50}")

    X, y, dates, feature_cols, ml_df = prepare_consumption_ml_data(df, product_name)

    if len(X) < 10:
        print(f"   [!] Insufficient data for {product_name} (only {len(X)} rows)")
        return None

    # Time-series split (80/20)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    dates_train, dates_test = dates[:split_idx], dates[split_idx:]

    results = {}

    # 1. Linear Regression
    print("   [1/6] Training Linear Regression...")
    model, y_pred, metrics = train_linear_regression(X_train, y_train, X_test, y_test)
    results['Linear Regression'] = {
        'model': model, 'predictions': y_pred, 'metrics': metrics,
        'dates_test': dates_test, 'y_test': y_test
    }
    print(f"      RMSE: {metrics['RMSE']}, R2: {metrics['R2']}")

    # 2. Random Forest
    print("   [2/6] Training Random Forest...")
    model, y_pred, metrics = train_random_forest(X_train, y_train, X_test, y_test)
    results['Random Forest'] = {
        'model': model, 'predictions': y_pred, 'metrics': metrics,
        'dates_test': dates_test, 'y_test': y_test
    }
    print(f"      RMSE: {metrics['RMSE']}, R2: {metrics['R2']}")

    # 3. Gradient Boosting
    print("   [3/6] Training Gradient Boosting...")
    model, y_pred, metrics = train_gradient_boosting(X_train, y_train, X_test, y_test)
    results['Gradient Boosting'] = {
        'model': model, 'predictions': y_pred, 'metrics': metrics,
        'dates_test': dates_test, 'y_test': y_test
    }
    print(f"      RMSE: {metrics['RMSE']}, R2: {metrics['R2']}")

    # 4. XGBoost
    print("   [4/6] Training XGBoost...")
    model, y_pred, metrics = train_xgboost(X_train, y_train, X_test, y_test)
    results['XGBoost'] = {
        'model': model, 'predictions': y_pred, 'metrics': metrics,
        'dates_test': dates_test, 'y_test': y_test
    }
    print(f"      RMSE: {metrics['RMSE']}, R2: {metrics['R2']}")

    # 5. ARIMA
    print("   [5/6] Training ARIMA...")
    product_df = ml_df[['Date', 'Quantity']].copy()
    model_arima, y_pred_arima, metrics_arima, train_ts, test_ts = train_arima(product_df)
    results['ARIMA'] = {
        'model': model_arima, 'predictions': y_pred_arima, 'metrics': metrics_arima,
        'train_ts': train_ts, 'test_ts': test_ts
    }
    if metrics_arima and metrics_arima.get('RMSE', 999) < 999:
        print(f"      RMSE: {metrics_arima['RMSE']}, R2: {metrics_arima['R2']}")
    else:
        print(f"      [!] ARIMA could not be fitted")

    # 6. Holt-Winters (Exponential Smoothing)
    print("   [6/6] Training Holt-Winters...")
    model_hw, y_pred_hw, metrics_hw, train_ts_hw, test_ts_hw = train_holt_winters(product_df)
    results['Holt-Winters'] = {
        'model': model_hw, 'predictions': y_pred_hw, 'metrics': metrics_hw,
        'train_ts': train_ts_hw, 'test_ts': test_ts_hw
    }
    if metrics_hw and metrics_hw.get('RMSE', 999) < 999:
        print(f"      RMSE: {metrics_hw['RMSE']}, R2: {metrics_hw['R2']}")
    else:
        print(f"      [!] Holt-Winters could not be fitted")

    # Find best model
    best_model_name = min(results, key=lambda k: results[k]['metrics']['RMSE'])
    print(f"\n   >> Best Model: {best_model_name} "
          f"(RMSE: {results[best_model_name]['metrics']['RMSE']})")

    # Store metadata
    results['_meta'] = {
        'product': product_name,
        'best_model': best_model_name,
        'X_train': X_train, 'X_test': X_test,
        'y_train': y_train, 'y_test': y_test,
        'dates_train': dates_train, 'dates_test': dates_test,
        'feature_cols': feature_cols,
        'ml_df': ml_df
    }

    return results


def forecast_future(results, product_name, months_ahead=12):
    """Generate future forecasts using the best model."""
    meta = results['_meta']
    best_model_name = meta['best_model']
    best_result = results[best_model_name]

    if best_model_name in ['ARIMA', 'Holt-Winters']:
        model = best_result['model']
        if model is None:
            return None, None

        if best_model_name == 'ARIMA':
            forecast = model.predict(n_periods=months_ahead)
        else:
            forecast = model.forecast(months_ahead)

        last_date = meta['ml_df']['Date'].max()
        future_dates = pd.date_range(start=last_date + pd.DateOffset(months=1),
                                     periods=months_ahead, freq='MS')
        return future_dates, np.array(forecast)
    else:
        # For ML models, use last known features and project forward
        ml_df = meta['ml_df']
        last_row = ml_df.iloc[-1]
        model = best_result['model']
        feature_cols = meta['feature_cols']

        future_dates = []
        future_predictions = []
        current_quantity = last_row['Quantity']
        lag_values = list(ml_df['Quantity'].tail(12).values)

        last_date = ml_df['Date'].max()

        for i in range(months_ahead):
            future_date = last_date + pd.DateOffset(months=i + 1)
            month_num = future_date.month
            year = future_date.year
            quarter = (month_num - 1) // 3 + 1

            features = {
                'Year': year,
                'Month_Num': month_num,
                'Quarter': quarter,
                'Is_Summer': 1 if month_num in [4, 5, 6] else 0,
                'Is_Winter': 1 if month_num in [11, 12, 1, 2] else 0,
                'Is_Monsoon': 1 if month_num in [7, 8, 9] else 0,
                'Lag_1': lag_values[-1] if len(lag_values) >= 1 else current_quantity,
                'Lag_2': lag_values[-2] if len(lag_values) >= 2 else current_quantity,
                'Lag_3': lag_values[-3] if len(lag_values) >= 3 else current_quantity,
                'Lag_6': lag_values[-6] if len(lag_values) >= 6 else current_quantity,
                'Lag_12': lag_values[-12] if len(lag_values) >= 12 else current_quantity,
                'Rolling_3': np.mean(lag_values[-3:]) if len(lag_values) >= 3 else current_quantity,
                'Rolling_6': np.mean(lag_values[-6:]) if len(lag_values) >= 6 else current_quantity,
                'Rolling_12': np.mean(lag_values[-12:]) if len(lag_values) >= 12 else current_quantity,
            }

            X_future = np.array([[features[col] for col in feature_cols]])
            pred = model.predict(X_future)[0]

            future_dates.append(future_date)
            future_predictions.append(pred)
            lag_values.append(pred)

        return pd.DatetimeIndex(future_dates), np.array(future_predictions)


def train_and_save_all():
    """Train models for all products and save results."""
    df = load_consumption_data()
    products = get_product_list()
    all_results = {}

    print("=" * 60)
    print(" MODULE A - CONSUMPTION TREND PREDICTION")
    print("=" * 60)

    for product in products:
        results = train_all_models_for_product(df, product)
        if results is not None:
            all_results[product] = results

    # Save summary
    print("\n" + "=" * 60)
    print(" SUMMARY - Model Comparison")
    print("=" * 60)

    summary_rows = []
    for product, results in all_results.items():
        for model_name, result in results.items():
            if model_name == '_meta':
                continue
            metrics = result['metrics']
            summary_rows.append({
                'Product': product,
                'Model': model_name,
                'MAE': metrics['MAE'],
                'RMSE': metrics['RMSE'],
                'R2': metrics['R2'],
                'MAPE': metrics['MAPE'],
                'Is_Best': '*' if results['_meta']['best_model'] == model_name else ''
            })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(MODELS_DIR, 'consumption_model_summary.csv'), index=False)
    print(summary_df.to_string(index=False))

    # Save all results
    joblib.dump(all_results, os.path.join(MODELS_DIR, 'consumption_results.pkl'))
    print(f"\n[OK] All models saved to {MODELS_DIR}/consumption_results.pkl")

    return all_results


if __name__ == "__main__":
    all_results = train_and_save_all()
