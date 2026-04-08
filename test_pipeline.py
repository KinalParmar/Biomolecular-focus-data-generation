"""
Test script to verify the complete pipeline works
"""
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

print("=" * 60)
print("TESTING BIOMARKER SYNTHETIC DATA GENERATION PIPELINE")
print("=" * 60)

# 1. Load test data
print("\n[1/7] Loading test dataset...")
df = pd.read_csv("data/test_biomarkers.csv")
print(f"✅ Loaded: {df.shape[0]} samples, {df.shape[1]-1} features")
print(f"   Class distribution: {dict(df['Label'].value_counts())}")

X = df.drop('Label', axis=1).values.astype(np.float32)
y = df['Label'].values.astype(np.int32)
feature_names = list(df.drop('Label', axis=1).columns)

# 2. Split and scale
print("\n[2/7] Splitting and scaling data...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print(f"✅ Train: {X_train_scaled.shape[0]} samples, Test: {X_test_scaled.shape[0]} samples")

# 3. Baseline model
print("\n[3/7] Training baseline model...")
from src.baseline_model import BaselineModel
baseline = BaselineModel()
baseline.train_xgboost(X_train_scaled, y_train)
baseline_metrics = baseline.evaluate_xgboost(X_test_scaled, y_test)
print(f"✅ Baseline Accuracy: {baseline_metrics['accuracy']:.4f}")
print(f"   F1-Score: {baseline_metrics['f1']:.4f}")

# 4. SMOTE synthesis
print("\n[4/7] Generating SMOTE synthetic data...")
from src.synthetic_data_generator import SMOTEGenerator
smote_gen = SMOTEGenerator()
X_smote, y_smote = smote_gen.generate(X_train_scaled, y_train, sampling_strategy=0.8)
X_smote_only, y_smote_only = smote_gen.get_synthetic_only()
print(f"✅ Generated {len(X_smote_only)} SMOTE synthetic samples")

# 5. VAE synthesis
print("\n[5/7] Generating VAE synthetic data...")
from src.synthetic_data_generator import VAEGenerator
vae_gen = VAEGenerator(input_dim=X_train_scaled.shape[1], latent_dim=8, hidden_dim=64)
vae_gen.train(X_train_scaled, y_train, epochs=20, batch_size=16, learning_rate=1e-3, verbose=False)
n_minority = np.sum(y_train == 1)
X_vae_combined, y_vae_combined = vae_gen.generate_combined(X_train_scaled, y_train, n_synthetic_minority=n_minority)
X_vae_only, y_vae_only = vae_gen.get_synthetic_only()
print(f"✅ Generated {len(X_vae_only)} VAE synthetic samples")

# 6. Biological constraints
print("\n[6/7] Applying biological constraints...")
from src.biological_constraints import BiologicalConstraintValidator
validator = BiologicalConstraintValidator(X_train_scaled, feature_names, scaler=scaler)
X_vae_filtered, y_vae_filtered, _ = validator.filter_synthetic_samples(X_vae_only, y_vae_only, verbose=False)
X_smote_filtered, y_smote_filtered, _ = validator.filter_synthetic_samples(X_smote_only, y_smote_only, verbose=False)
print(f"✅ VAE samples passed: {len(X_vae_filtered)}/{len(X_vae_only)}")
print(f"   SMOTE samples passed: {len(X_smote_filtered)}/{len(X_smote_only)}")

# 7. Models with synthetic data
print("\n[7/7] Training models with synthetic data...")
X_vae_combined_all = np.vstack([X_train_scaled, X_vae_filtered])
y_vae_combined_all = np.concatenate([y_train, y_vae_filtered])
vae_model = BaselineModel()
vae_model.train_xgboost(X_vae_combined_all, y_vae_combined_all)
vae_metrics = vae_model.evaluate_xgboost(X_test_scaled, y_test)

X_smote_combined_all = np.vstack([X_train_scaled, X_smote_filtered])
y_smote_combined_all = np.concatenate([y_train, y_smote_filtered])
smote_model = BaselineModel()
smote_model.train_xgboost(X_smote_combined_all, y_smote_combined_all)
smote_metrics = smote_model.evaluate_xgboost(X_test_scaled, y_test)

print(f"✅ VAE Model Accuracy: {vae_metrics['accuracy']:.4f}")
print(f"   SMOTE Model Accuracy: {smote_metrics['accuracy']:.4f}")

# Summary
print("\n" + "=" * 60)
print("PIPELINE RESULTS SUMMARY")
print("=" * 60)
print(f"Baseline: {baseline_metrics['accuracy']:.4f} accuracy")
print(f"VAE:      {vae_metrics['accuracy']:.4f} accuracy")
print(f"SMOTE:    {smote_metrics['accuracy']:.4f} accuracy")
print("\n✅ ALL PIPELINE STAGES COMPLETED SUCCESSFULLY!")
print("=" * 60)
