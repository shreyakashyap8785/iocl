"""
Module B - Pipeline Failure / Condition Prediction
Petroleum Sector Analytics
Trains 7 classification models with hyperparameter tuning and compares performance.
"""

import pandas as pd
import numpy as np
import os
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, confusion_matrix,
    precision_recall_curve, average_precision_score
)
from sklearn.preprocessing import label_binarize
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

from data_preprocessing import load_pipeline_data, prepare_pipeline_ml_data

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)


def evaluate_classifier(y_true, y_pred, y_proba, class_names):
    """Compute comprehensive classification metrics."""
    metrics = {
        'Accuracy': round(accuracy_score(y_true, y_pred), 4),
        'Precision_Macro': round(precision_score(y_true, y_pred, average='macro', zero_division=0), 4),
        'Recall_Macro': round(recall_score(y_true, y_pred, average='macro', zero_division=0), 4),
        'F1_Macro': round(f1_score(y_true, y_pred, average='macro', zero_division=0), 4),
        'Precision_Weighted': round(precision_score(y_true, y_pred, average='weighted', zero_division=0), 4),
        'Recall_Weighted': round(recall_score(y_true, y_pred, average='weighted', zero_division=0), 4),
        'F1_Weighted': round(f1_score(y_true, y_pred, average='weighted', zero_division=0), 4),
    }

    # ROC AUC (multi-class)
    if y_proba is not None:
        try:
            if len(class_names) == 2:
                metrics['ROC_AUC'] = round(roc_auc_score(y_true, y_proba[:, 1]), 4)
            else:
                metrics['ROC_AUC'] = round(
                    roc_auc_score(y_true, y_proba, multi_class='ovr', average='macro'), 4
                )
        except Exception:
            metrics['ROC_AUC'] = 0.0
    else:
        metrics['ROC_AUC'] = 0.0

    # Confusion Matrix
    metrics['Confusion_Matrix'] = confusion_matrix(y_true, y_pred)

    # Per-class metrics
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
    metrics['Classification_Report'] = report

    return metrics


def train_logistic_regression(X_train, y_train, X_test, y_test, class_names):
    """Train Logistic Regression with RandomizedSearch."""
    print("   [1/7] Training Logistic Regression...")

    param_dist = {
        'C': [0.1, 1, 10],
        'solver': ['lbfgs'],
        'max_iter': [1000],
        'class_weight': ['balanced', None]
    }

    model = LogisticRegression(random_state=42)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    search = RandomizedSearchCV(model, param_dist, n_iter=6, cv=cv, scoring='f1_macro', n_jobs=-1, verbose=0, refit=True, random_state=42)
    search.fit(X_train, y_train)

    best = search.best_estimator_
    y_pred = best.predict(X_test)
    y_proba = best.predict_proba(X_test)

    metrics = evaluate_classifier(y_test, y_pred, y_proba, class_names)
    metrics['Best_Params'] = search.best_params_
    print(f"      Accuracy: {metrics['Accuracy']}, F1: {metrics['F1_Macro']}, ROC-AUC: {metrics['ROC_AUC']}")

    return best, y_pred, y_proba, metrics


def train_random_forest(X_train, y_train, X_test, y_test, class_names):
    """Train Random Forest Classifier with RandomizedSearch."""
    print("   [2/7] Training Random Forest...")

    param_dist = {
        'n_estimators': [100, 200, 300],
        'max_depth': [5, 10, None],
        'min_samples_split': [2, 5],
        'class_weight': ['balanced']
    }

    model = RandomForestClassifier(random_state=42, n_jobs=-1)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    search = RandomizedSearchCV(model, param_dist, n_iter=10, cv=cv, scoring='f1_macro', n_jobs=-1, verbose=0, refit=True, random_state=42)
    search.fit(X_train, y_train)

    best = search.best_estimator_
    y_pred = best.predict(X_test)
    y_proba = best.predict_proba(X_test)

    metrics = evaluate_classifier(y_test, y_pred, y_proba, class_names)
    metrics['Best_Params'] = search.best_params_
    metrics['Feature_Importance'] = best.feature_importances_
    print(f"      Accuracy: {metrics['Accuracy']}, F1: {metrics['F1_Macro']}, ROC-AUC: {metrics['ROC_AUC']}")

    return best, y_pred, y_proba, metrics


def train_gradient_boosting(X_train, y_train, X_test, y_test, class_names):
    """Train Gradient Boosting Classifier with RandomizedSearch."""
    print("   [3/7] Training Gradient Boosting...")

    param_dist = {
        'n_estimators': [100, 200],
        'learning_rate': [0.05, 0.1],
        'max_depth': [3, 5],
        'subsample': [0.8, 1.0]
    }

    model = GradientBoostingClassifier(random_state=42)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    search = RandomizedSearchCV(model, param_dist, n_iter=10, cv=cv, scoring='f1_macro', n_jobs=-1, verbose=0, refit=True, random_state=42)
    search.fit(X_train, y_train)

    best = search.best_estimator_
    y_pred = best.predict(X_test)
    y_proba = best.predict_proba(X_test)

    metrics = evaluate_classifier(y_test, y_pred, y_proba, class_names)
    metrics['Best_Params'] = search.best_params_
    metrics['Feature_Importance'] = best.feature_importances_
    print(f"      Accuracy: {metrics['Accuracy']}, F1: {metrics['F1_Macro']}, ROC-AUC: {metrics['ROC_AUC']}")

    return best, y_pred, y_proba, metrics


def train_xgboost(X_train, y_train, X_test, y_test, class_names):
    """Train XGBoost Classifier with RandomizedSearch."""
    print("   [4/7] Training XGBoost...")

    param_dist = {
        'n_estimators': [100, 200],
        'learning_rate': [0.05, 0.1],
        'max_depth': [3, 5, 7],
        'subsample': [0.8, 1.0],
        'colsample_bytree': [0.8, 1.0],
        'gamma': [0, 0.1]
    }

    model = XGBClassifier(random_state=42, verbosity=0, n_jobs=-1, use_label_encoder=False,
                          eval_metric='mlogloss')
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    search = RandomizedSearchCV(model, param_dist, n_iter=12, cv=cv, scoring='f1_macro', n_jobs=-1, verbose=0, refit=True, random_state=42)
    search.fit(X_train, y_train)

    best = search.best_estimator_
    y_pred = best.predict(X_test)
    y_proba = best.predict_proba(X_test)

    metrics = evaluate_classifier(y_test, y_pred, y_proba, class_names)
    metrics['Best_Params'] = search.best_params_
    metrics['Feature_Importance'] = best.feature_importances_
    print(f"      Accuracy: {metrics['Accuracy']}, F1: {metrics['F1_Macro']}, ROC-AUC: {metrics['ROC_AUC']}")

    return best, y_pred, y_proba, metrics


def train_lightgbm(X_train, y_train, X_test, y_test, class_names):
    """Train LightGBM Classifier with RandomizedSearch."""
    print("   [5/7] Training LightGBM...")

    param_dist = {
        'n_estimators': [100, 200],
        'learning_rate': [0.05, 0.1],
        'num_leaves': [15, 31],
        'max_depth': [5, -1],
        'is_unbalance': [True]
    }

    model = LGBMClassifier(random_state=42, verbose=-1, n_jobs=-1)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    search = RandomizedSearchCV(model, param_dist, n_iter=8, cv=cv, scoring='f1_macro', n_jobs=-1, verbose=0, refit=True, random_state=42)
    search.fit(X_train, y_train)

    best = search.best_estimator_
    y_pred = best.predict(X_test)
    y_proba = best.predict_proba(X_test)

    metrics = evaluate_classifier(y_test, y_pred, y_proba, class_names)
    metrics['Best_Params'] = search.best_params_
    metrics['Feature_Importance'] = best.feature_importances_
    print(f"      Accuracy: {metrics['Accuracy']}, F1: {metrics['F1_Macro']}, ROC-AUC: {metrics['ROC_AUC']}")

    return best, y_pred, y_proba, metrics


def train_svm(X_train, y_train, X_test, y_test, class_names):
    """Train SVM Classifier with RandomizedSearch."""
    print("   [6/7] Training SVM...")

    param_dist = {
        'C': [1, 10],
        'kernel': ['rbf'],
        'gamma': ['scale', 'auto'],
        'class_weight': ['balanced']
    }

    model = SVC(random_state=42, probability=True)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    search = RandomizedSearchCV(model, param_dist, n_iter=4, cv=cv, scoring='f1_macro', n_jobs=-1, verbose=0, refit=True, random_state=42)
    search.fit(X_train, y_train)

    best = search.best_estimator_
    y_pred = best.predict(X_test)
    y_proba = best.predict_proba(X_test)

    metrics = evaluate_classifier(y_test, y_pred, y_proba, class_names)
    metrics['Best_Params'] = search.best_params_
    print(f"      Accuracy: {metrics['Accuracy']}, F1: {metrics['F1_Macro']}, ROC-AUC: {metrics['ROC_AUC']}")

    return best, y_pred, y_proba, metrics


def train_knn(X_train, y_train, X_test, y_test, class_names):
    """Train K-Nearest Neighbors with RandomizedSearch."""
    print("   [7/7] Training KNN...")

    param_dist = {
        'n_neighbors': [3, 5, 7, 11],
        'weights': ['uniform', 'distance'],
        'metric': ['euclidean', 'manhattan']
    }

    model = KNeighborsClassifier(n_jobs=-1)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    search = RandomizedSearchCV(model, param_dist, n_iter=8, cv=cv, scoring='f1_macro', n_jobs=-1, verbose=0, refit=True, random_state=42)
    search.fit(X_train, y_train)

    best = search.best_estimator_
    y_pred = best.predict(X_test)
    y_proba = best.predict_proba(X_test)

    metrics = evaluate_classifier(y_test, y_pred, y_proba, class_names)
    metrics['Best_Params'] = search.best_params_
    print(f"      Accuracy: {metrics['Accuracy']}, F1: {metrics['F1_Macro']}, ROC-AUC: {metrics['ROC_AUC']}")

    return best, y_pred, y_proba, metrics


def train_all_pipeline_models():
    """Train all 7 classification models and compare."""
    print("=" * 60)
    print(" MODULE B - PIPELINE FAILURE / CONDITION PREDICTION")
    print("=" * 60)

    # Load and prepare data
    print("\n[*] Loading pipeline data...")
    df = load_pipeline_data()
    X, y, feature_cols, le_condition, le_material, le_grade, scaler, processed_df = \
        prepare_pipeline_ml_data(df)

    class_names = le_condition.classes_.tolist()
    print(f"   Classes: {class_names}")
    print(f"   Features: {len(feature_cols)}")
    print(f"   Samples: {len(X)}")

    # Apply SMOTE for class balance
    print("\n[*] Applying SMOTE for class balance...")
    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X, y)
    print(f"   Original: {np.bincount(y)} -> Resampled: {np.bincount(y_resampled)}")

    # Train/Test Split (stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X_resampled, y_resampled, test_size=0.2, random_state=42, stratify=y_resampled
    )
    print(f"   Train: {len(X_train)}, Test: {len(X_test)}")

    # Train all models
    print(f"\n{'-' * 50}")
    print("  Training 7 Classification Models")
    print(f"{'-' * 50}")

    results = {}

    # 1. Logistic Regression
    model, y_pred, y_proba, metrics = train_logistic_regression(
        X_train, y_train, X_test, y_test, class_names)
    results['Logistic Regression'] = {
        'model': model, 'predictions': y_pred, 'probabilities': y_proba, 'metrics': metrics
    }

    # 2. Random Forest
    model, y_pred, y_proba, metrics = train_random_forest(
        X_train, y_train, X_test, y_test, class_names)
    results['Random Forest'] = {
        'model': model, 'predictions': y_pred, 'probabilities': y_proba, 'metrics': metrics
    }

    # 3. Gradient Boosting
    model, y_pred, y_proba, metrics = train_gradient_boosting(
        X_train, y_train, X_test, y_test, class_names)
    results['Gradient Boosting'] = {
        'model': model, 'predictions': y_pred, 'probabilities': y_proba, 'metrics': metrics
    }

    # 4. XGBoost
    model, y_pred, y_proba, metrics = train_xgboost(
        X_train, y_train, X_test, y_test, class_names)
    results['XGBoost'] = {
        'model': model, 'predictions': y_pred, 'probabilities': y_proba, 'metrics': metrics
    }

    # 5. LightGBM
    model, y_pred, y_proba, metrics = train_lightgbm(
        X_train, y_train, X_test, y_test, class_names)
    results['LightGBM'] = {
        'model': model, 'predictions': y_pred, 'probabilities': y_proba, 'metrics': metrics
    }

    # 6. SVM
    model, y_pred, y_proba, metrics = train_svm(
        X_train, y_train, X_test, y_test, class_names)
    results['SVM'] = {
        'model': model, 'predictions': y_pred, 'probabilities': y_proba, 'metrics': metrics
    }

    # 7. KNN
    model, y_pred, y_proba, metrics = train_knn(
        X_train, y_train, X_test, y_test, class_names)
    results['KNN'] = {
        'model': model, 'predictions': y_pred, 'probabilities': y_proba, 'metrics': metrics
    }

    # Find best model
    best_model_name = max(results, key=lambda k: results[k]['metrics']['F1_Macro'])
    print(f"\n{'---' * 17}")
    print(f"   >> Best Model: {best_model_name}")
    print(f"      Accuracy: {results[best_model_name]['metrics']['Accuracy']}")
    print(f"      F1 Macro: {results[best_model_name]['metrics']['F1_Macro']}")
    print(f"      ROC-AUC:  {results[best_model_name]['metrics']['ROC_AUC']}")
    print(f"{'-' * 50}")

    # Store metadata
    results['_meta'] = {
        'best_model': best_model_name,
        'class_names': class_names,
        'feature_cols': feature_cols,
        'X_train': X_train, 'X_test': X_test,
        'y_train': y_train, 'y_test': y_test,
        'le_condition': le_condition,
        'le_material': le_material,
        'le_grade': le_grade,
        'scaler': scaler,
        'processed_df': processed_df
    }

    # Summary table
    print("\n" + "=" * 60)
    print(" SUMMARY - Model Comparison")
    print("=" * 60)

    summary_rows = []
    for model_name, result in results.items():
        if model_name == '_meta':
            continue
        m = result['metrics']
        summary_rows.append({
            'Model': model_name,
            'Accuracy': m['Accuracy'],
            'Precision': m['Precision_Macro'],
            'Recall': m['Recall_Macro'],
            'F1_Macro': m['F1_Macro'],
            'ROC_AUC': m['ROC_AUC'],
            'Is_Best': '*' if best_model_name == model_name else ''
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(MODELS_DIR, 'pipeline_model_summary.csv'), index=False)
    print(summary_df.to_string(index=False))

    # Save results
    joblib.dump(results, os.path.join(MODELS_DIR, 'pipeline_results.pkl'))
    print(f"\n[OK] All models saved to {MODELS_DIR}/pipeline_results.pkl")

    return results


if __name__ == "__main__":
    results = train_all_pipeline_models()
