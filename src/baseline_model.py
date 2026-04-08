"""
Baseline Model Module
Trains Random Forest and XGBoost models on real biomarker data
Highlights class imbalance problem and establishes performance baselines
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, roc_auc_score, confusion_matrix, 
                             classification_report, roc_curve, auc)
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import cross_val_score


class BaselineModel:
    """
    Train and evaluate baseline ML models on real biomarker data
    """
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.rf_model = None
        self.xgb_model = None
        self.rf_predictions = None
        self.xgb_predictions = None
        self.rf_proba = None
        self.xgb_proba = None
        self.metrics = {}
        
    def train_random_forest(self, X_train, y_train, n_estimators=100):
        """Train Random Forest model"""
        print("\n" + "=" * 80)
        print("BASELINE MODEL 1: RANDOM FOREST")
        print("=" * 80)
        
        self.rf_model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=10,
            min_samples_split=5,
            random_state=self.random_state,
            n_jobs=-1
        )
        
        self.rf_model.fit(X_train, y_train)
        print(f"[OK] Random Forest trained on {X_train.shape[0]} biomarker samples")
        print(f"  Number of trees: {n_estimators}")
        
        return self.rf_model
    
    def train_xgboost(self, X_train, y_train):
        """Train XGBoost model"""
        print("\n" + "=" * 80)
        print("BASELINE MODEL 2: XGBOOST")
        print("=" * 80)
        
        # Handle class imbalance with scale_pos_weight
        neg, pos = np.bincount(y_train)
        scale_pos_weight = neg / pos
        
        self.xgb_model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            scale_pos_weight=scale_pos_weight,
            random_state=self.random_state,
            n_jobs=-1,
            verbosity=0
        )
        
        self.xgb_model.fit(X_train, y_train)
        print(f"[OK] XGBoost trained on {X_train.shape[0]} biomarker samples")
        print(f"  Scale pos weight (imbalance adjustment): {scale_pos_weight:.2f}")
        
        return self.xgb_model
    
    def evaluate_model(self, model, X_test, y_test, model_name="Model"):
        """Evaluate model performance"""
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        
        # Compute metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_proba)
        
        print(f"\n{model_name} PERFORMANCE METRICS:")
        print("-" * 50)
        print(f"  Accuracy:  {accuracy:.4f} (Correct predictions)")
        print(f"  Precision: {precision:.4f} (Disease cases predicted correctly)")
        print(f"  Recall:    {recall:.4f} (Disease cases detected)")
        print(f"  F1-Score:  {f1:.4f} (Harmonic mean)")
        print(f"  ROC-AUC:   {roc_auc:.4f} (Area under curve)")
        
        # Confusion matrix
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        print(f"\n  Confusion Matrix:")
        print(f"    True Negatives:  {tn} (Healthy, correctly identified)")
        print(f"    False Positives: {fp} (Healthy, incorrectly flagged as disease)")
        print(f"    False Negatives: {fn} (Disease, missed - CRITICAL)")
        print(f"    True Positives:  {tp} (Disease, correctly identified)")
        
        metrics_dict = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'roc_auc': roc_auc,
            'confusion_matrix': (tn, fp, fn, tp)
        }
        
        return y_pred, y_proba, metrics_dict
    
    def evaluate_xgboost(self, X_test, y_test):
        """Evaluate XGBoost model silently (for Streamlit app)"""
        if self.xgb_model is None:
            raise ValueError("XGBoost model not trained yet")
        
        y_pred = self.xgb_model.predict(X_test)
        y_proba = self.xgb_model.predict_proba(X_test)[:, 1]
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_proba)
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'roc_auc': roc_auc
        }
    
    def evaluate_both_models(self, X_test, y_test):
        """Evaluate both RF and XGBoost"""
        print("\n" + "=" * 80)
        print("BASELINE MODELS EVALUATION")
        print("=" * 80)
        
        rf_pred, rf_proba, rf_metrics = self.evaluate_model(
            self.rf_model, X_test, y_test, "RANDOM FOREST"
        )
        
        xgb_pred, xgb_proba, xgb_metrics = self.evaluate_model(
            self.xgb_model, X_test, y_test, "XGBOOST"
        )
        
        self.rf_predictions = rf_pred
        self.rf_proba = rf_proba
        self.xgb_predictions = xgb_pred
        self.xgb_proba = xgb_proba
        self.metrics = {
            'RF': rf_metrics,
            'XGBoost': xgb_metrics
        }
        
        return rf_metrics, xgb_metrics
    
    def get_feature_importance(self, feature_names, top_n=10):
        """Get feature importance from both models"""
        print("\n" + "=" * 80)
        print("IMPORTANT BIOMARKERS (Feature Importance)")
        print("=" * 80)
        
        # XGBoost feature importance
        xgb_importance = self.xgb_model.feature_importances_
        xgb_idx = np.argsort(xgb_importance)[-top_n:][::-1]
        
        print(f"\nTop {top_n} biomarkers by XGBoost importance:")
        for rank, idx in enumerate(xgb_idx, 1):
            print(f"  {rank}. {feature_names[idx]}: {xgb_importance[idx]:.4f}")
        
        return xgb_idx
    
    def compare_models(self):
        """Compare model metrics"""
        print("\n" + "=" * 80)
        print("MODEL COMPARISON")
        print("=" * 80)
        
        comparison_df = pd.DataFrame({
            'Random Forest': self.metrics['RF'],
            'XGBoost': self.metrics['XGBoost']
        }).T
        
        print("\n", comparison_df[['accuracy', 'precision', 'recall', 'f1', 'roc_auc']])
        
        return comparison_df


def main():
    """Demo baseline model training"""
    from data_loader import BiomarkerDataLoader
    
    # Load data
    loader = BiomarkerDataLoader()
    loader.load_data()
    loader.explore_data()
    X_train, X_test, y_train, y_test = loader.split_data()
    
    # Train baseline models
    baseline = BaselineModel()
    baseline.train_random_forest(X_train, y_train)
    baseline.train_xgboost(X_train, y_train)
    
    # Evaluate
    baseline.evaluate_both_models(X_test, y_test)
    baseline.get_feature_importance(loader.feature_names)
    baseline.compare_models()


if __name__ == "__main__":
    main()
