"""
Data Preprocessing Module
Petroleum Sector Analytics: Consumption Forecasting & Pipeline Predictive Maintenance
Handles data loading, cleaning, feature engineering for both datasets.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import os
import warnings
warnings.filterwarnings('ignore')

# ─── Paths ───────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONSUMPTION_PATH = os.path.join(BASE_DIR, "productconsumption.csv")
PIPELINE_PATH = os.path.join(BASE_DIR, "market_pipe_thickness_loss_dataset.csv")

# ─── Month Mapping ───────────────────────────────────────────────────────────
MONTH_MAP = {
    'January': 1, 'February': 2, 'March': 3, 'April': 4,
    'May': 5, 'June': 6, 'July': 7, 'August': 8,
    'September': 9, 'October': 10, 'November': 11, 'December': 12
}


def load_consumption_data():
    """Load and preprocess petroleum consumption dataset."""
    df = pd.read_csv(CONSUMPTION_PATH)

    # Rename columns for consistency
    df.columns = ['Month', 'Year', 'Product', 'Quantity', 'Updated_Date']

    # Convert types
    df['Year'] = df['Year'].astype(int)
    df['Quantity'] = pd.to_numeric(df['Quantity'], errors='coerce')

    # Create month number
    df['Month_Num'] = df['Month'].map(MONTH_MAP)

    # Create proper datetime
    df['Date'] = pd.to_datetime(
        df['Year'].astype(str) + '-' + df['Month_Num'].astype(str) + '-01',
        format='%Y-%m-%d',
        errors='coerce'
    )

    # Drop rows with NaN quantity or date
    df = df.dropna(subset=['Quantity', 'Date'])

    # Sort by product and date
    df = df.sort_values(['Product', 'Date']).reset_index(drop=True)

    # Feature Engineering
    df['Quarter'] = df['Month_Num'].apply(lambda m: (m - 1) // 3 + 1)
    df['Is_Summer'] = df['Month_Num'].apply(lambda m: 1 if m in [4, 5, 6] else 0)
    df['Is_Winter'] = df['Month_Num'].apply(lambda m: 1 if m in [11, 12, 1, 2] else 0)
    df['Is_Monsoon'] = df['Month_Num'].apply(lambda m: 1 if m in [7, 8, 9] else 0)

    # Lag features per product
    for lag in [1, 2, 3, 6, 12]:
        df[f'Lag_{lag}'] = df.groupby('Product')['Quantity'].shift(lag)

    # Rolling mean features
    df['Rolling_3'] = df.groupby('Product')['Quantity'].transform(
        lambda x: x.rolling(3, min_periods=1).mean()
    )
    df['Rolling_6'] = df.groupby('Product')['Quantity'].transform(
        lambda x: x.rolling(6, min_periods=1).mean()
    )
    df['Rolling_12'] = df.groupby('Product')['Quantity'].transform(
        lambda x: x.rolling(12, min_periods=1).mean()
    )

    # YoY growth
    df['YoY_Growth'] = df.groupby('Product')['Quantity'].pct_change(12) * 100

    return df


def load_pipeline_data():
    """Load and preprocess pipeline thickness loss dataset."""
    df = pd.read_csv(PIPELINE_PATH)

    # Handle missing values
    df = df.dropna()

    # Feature Engineering
    df['Thickness_Ratio'] = df['Thickness_Loss_mm'] / df['Thickness_mm']
    df['Remaining_Thickness'] = df['Thickness_mm'] - df['Thickness_Loss_mm']
    df['Pressure_per_mm'] = df['Max_Pressure_psi'] / df['Pipe_Size_mm']
    df['Corrosion_Rate'] = df['Corrosion_Impact_Percent'] / df['Time_Years'].replace(0, 1)
    df['Material_Loss_Rate'] = df['Material_Loss_Percent'] / df['Time_Years'].replace(0, 1)
    df['Stress_Factor'] = (df['Max_Pressure_psi'] * df['Pipe_Size_mm']) / (2 * df['Thickness_mm'])
    df['Temp_Corrosion_Interaction'] = df['Temperature_C'] * df['Corrosion_Impact_Percent']

    return df


def prepare_consumption_ml_data(df, product_name):
    """Prepare consumption data for ML models for a specific product."""
    product_df = df[df['Product'] == product_name].copy()
    product_df = product_df.sort_values('Date').reset_index(drop=True)

    # Features for ML models
    feature_cols = ['Year', 'Month_Num', 'Quarter', 'Is_Summer', 'Is_Winter',
                    'Is_Monsoon', 'Lag_1', 'Lag_2', 'Lag_3', 'Lag_6', 'Lag_12',
                    'Rolling_3', 'Rolling_6', 'Rolling_12']

    # Drop NaN rows (due to lag features)
    ml_df = product_df.dropna(subset=feature_cols)

    X = ml_df[feature_cols].values
    y = ml_df['Quantity'].values
    dates = ml_df['Date'].values

    return X, y, dates, feature_cols, ml_df


def prepare_pipeline_ml_data(df):
    """Prepare pipeline data for classification models."""
    # Encode target
    le_condition = LabelEncoder()
    df['Condition_Encoded'] = le_condition.fit_transform(df['Condition'])

    # Encode categorical features
    le_material = LabelEncoder()
    le_grade = LabelEncoder()
    df['Material_Encoded'] = le_material.fit_transform(df['Material'])
    df['Grade_Encoded'] = le_grade.fit_transform(df['Grade'])

    # Feature columns
    feature_cols = [
        'Pipe_Size_mm', 'Thickness_mm', 'Max_Pressure_psi', 'Temperature_C',
        'Corrosion_Impact_Percent', 'Thickness_Loss_mm', 'Material_Loss_Percent',
        'Time_Years', 'Material_Encoded', 'Grade_Encoded',
        'Thickness_Ratio', 'Remaining_Thickness', 'Pressure_per_mm',
        'Corrosion_Rate', 'Material_Loss_Rate', 'Stress_Factor',
        'Temp_Corrosion_Interaction'
    ]

    X = df[feature_cols].values
    y = df['Condition_Encoded'].values

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, feature_cols, le_condition, le_material, le_grade, scaler, df


def get_product_list():
    """Return list of unique petroleum products."""
    df = pd.read_csv(CONSUMPTION_PATH)
    df.columns = ['Month', 'Year', 'Product', 'Quantity', 'Updated_Date']
    return sorted(df['Product'].unique().tolist())


def get_pipeline_materials():
    """Return unique materials from pipeline data."""
    df = pd.read_csv(PIPELINE_PATH)
    return sorted(df['Material'].unique().tolist())


def get_pipeline_grades():
    """Return unique grades from pipeline data."""
    df = pd.read_csv(PIPELINE_PATH)
    return sorted(df['Grade'].unique().tolist())


if __name__ == "__main__":
    print("=" * 60)
    print("DATA PREPROCESSING - Petroleum Sector Analytics")
    print("=" * 60)

    # Test consumption data
    print("\n[*] Loading Consumption Data...")
    cons_df = load_consumption_data()
    print(f"   Rows: {len(cons_df)}, Columns: {len(cons_df.columns)}")
    print(f"   Products: {cons_df['Product'].nunique()}")
    print(f"   Date Range: {cons_df['Date'].min()} to {cons_df['Date'].max()}")
    print(f"   Products: {', '.join(get_product_list())}")

    # Test pipeline data
    print("\n[*] Loading Pipeline Data...")
    pipe_df = load_pipeline_data()
    print(f"   Rows: {len(pipe_df)}, Columns: {len(pipe_df.columns)}")
    print(f"   Conditions: {pipe_df['Condition'].value_counts().to_dict()}")
    print(f"   Materials: {', '.join(get_pipeline_materials())}")

    print("\n[OK] Data preprocessing complete!")
