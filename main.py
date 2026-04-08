"""
Main Orchestration Script
Runs the complete end-to-end pipeline for biologically-constrained adaptive
synthetic data generation and rare disease prediction
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime

# Import all modules
from src.data_loader import BiomarkerDataLoader
from src.baseline_model import BaselineModel
from src.synthetic_data_generator import SMOTEGenerator, VAEGenerator
from src.biological_constraints import BiologicalConstraintValidator
from src.adaptive_feedback import AdaptiveFeedbackLoop
from src.evaluator import SyntheticDataEvaluator


def print_header(title):
    """Print formatted header"""
    print("\n" + "=" * 100)
    print(" " * (50 - len(title)//2) + title)
    print("=" * 100)


def save_synthetic_data(X_synthetic, y_synthetic, output_dir="outputs"):
    """Save synthetic data to CSV"""
    os.makedirs(output_dir, exist_ok=True)
    
    feature_names = [f"Feature_{i}" for i in range(X_synthetic.shape[1])]
    
    df = pd.DataFrame(X_synthetic, columns=feature_names)
    df['Label'] = y_synthetic
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = os.path.join(output_dir, f"synthetic_data_{timestamp}.csv")
    
    df.to_csv(filepath, index=False)
    print(f"\n[OK] Synthetic data saved to: {filepath}")
    
    return filepath


def save_combined_data(X_real, y_real, X_synthetic, y_synthetic, output_dir="outputs"):
    """Save combined real + synthetic data to CSV"""
    os.makedirs(output_dir, exist_ok=True)
    
    X_combined = np.vstack([X_real, X_synthetic])
    y_combined = np.hstack([y_real, y_synthetic])
    
    # Create data source column
    data_source = np.hstack([
        np.zeros(len(X_real), dtype=int),  # 0 = real
        np.ones(len(X_synthetic), dtype=int)  # 1 = synthetic
    ])
    
    feature_names = [f"Feature_{i}" for i in range(X_combined.shape[1])]
    
    df = pd.DataFrame(X_combined, columns=feature_names)
    df['Label'] = y_combined
    df['Source'] = data_source
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = os.path.join(output_dir, f"combined_data_{timestamp}.csv")
    
    df.to_csv(filepath, index=False)
    print(f"[OK] Combined data saved to: {filepath}")
    
    return filepath


def run_full_pipeline():
    """Run complete project pipeline"""
    
    print_header("BIOLOGICALLY-CONSTRAINED ADAPTIVE SYNTHETIC DATA GENERATION")
    print_header("FOR BIOMOLECULAR PREDICTION")
    
    # =========================================================================
    # STEP 1: LOAD AND EXPLORE DATA
    # =========================================================================
    print_header("STEP 1: DATA LOADING & EXPLORATION")
    
    loader = BiomarkerDataLoader()
    X, y = loader.load_data()
    df_stats = loader.explore_data()
    X_train, X_test, y_train, y_test = loader.split_data()
    
    # =========================================================================
    # STEP 2: BASELINE MODEL TRAINING
    # =========================================================================
    print_header("STEP 2: BASELINE MODEL TRAINING")
    
    baseline_model = BaselineModel()
    baseline_model.train_random_forest(X_train, y_train)
    baseline_model.train_xgboost(X_train, y_train)
    rf_metrics, xgb_metrics = baseline_model.evaluate_both_models(X_test, y_test)
    baseline_model.get_feature_importance(loader.feature_names, top_n=10)
    baseline_model.compare_models()
    
    # Save baseline model reference (using XGBoost as main)
    baseline_xgb = baseline_model.xgb_model
    
    # =========================================================================
    # STEP 3: SYNTHETIC DATA GENERATION - SMOTE
    # =========================================================================
    print_header("STEP 3: SYNTHETIC DATA GENERATION - SMOTE")
    
    smote_gen = SMOTEGenerator()
    X_smote, y_smote = smote_gen.generate(X_train, y_train, sampling_strategy=0.8)
    X_smote_only, y_smote_only = smote_gen.get_synthetic_only()
    
    # =========================================================================
    # STEP 4: SYNTHETIC DATA GENERATION - VAE
    # =========================================================================
    print_header("STEP 4: SYNTHETIC DATA GENERATION - VAE (Advanced)")
    
    vae_gen = VAEGenerator(input_dim=X_train.shape[1], latent_dim=8, hidden_dim=64)
    vae_gen.train(X_train, y_train, epochs=50, batch_size=16, learning_rate=1e-3, verbose=True)
    X_vae_combined, y_vae_combined = vae_gen.generate_combined(X_train, y_train, 
                                                               n_synthetic_minority=len(X_train[y_train==1]))
    X_vae_only, y_vae_only = vae_gen.get_synthetic_only()
    
    # =========================================================================
    # STEP 5: BIOLOGICAL CONSTRAINT FILTERING
    # =========================================================================
    print_header("STEP 5: BIOLOGICAL CONSTRAINT FILTERING")
    
    constraint_validator = BiologicalConstraintValidator(
        X_train, loader.feature_names, scaler=loader.get_scaler()
    )
    
    print("\nFiltering VAE-generated synthetic data:")
    X_vae_filtered, y_vae_filtered, _ = constraint_validator.filter_synthetic_samples(
        X_vae_only, y_vae_only, verbose=True
    )
    
    print("\nFiltering SMOTE-generated synthetic data:")
    X_smote_filtered, y_smote_filtered, _ = constraint_validator.filter_synthetic_samples(
        X_smote_only, y_smote_only, verbose=True
    )
    
    # =========================================================================
    # STEP 6: MODEL TRAINING WITH SYNTHETIC DATA
    # =========================================================================
    print_header("STEP 6: MODEL TRAINING WITH SYNTHETIC DATA")
    
    # Combine real + filtered synthetic (VAE)
    X_vae_combined_final = np.vstack([X_train, X_vae_filtered])
    y_vae_combined_final = np.hstack([y_train, y_vae_filtered])
    
    # Combine real + filtered synthetic (SMOTE)
    X_smote_combined_final = np.vstack([X_train, X_smote_filtered])
    y_smote_combined_final = np.hstack([y_train, y_smote_filtered])
    
    print("\nTraining XGBoost with VAE synthetic data:")
    xgb_vae = BaselineModel().xgb_model
    from sklearn.ensemble import RandomForestClassifier
    xgb_vae_model = __import__('xgboost').XGBClassifier(
        n_estimators=100, max_depth=6, learning_rate=0.1,
        scale_pos_weight=len(X_vae_combined_final[y_vae_combined_final==0]) / 
                        len(X_vae_combined_final[y_vae_combined_final==1]),
        random_state=42, n_jobs=-1, verbosity=0
    )
    xgb_vae_model.fit(X_vae_combined_final, y_vae_combined_final)
    print("[OK] XGBoost trained on real + VAE synthetic data")
    
    print("\nTraining XGBoost with SMOTE synthetic data:")
    xgb_smote_model = __import__('xgboost').XGBClassifier(
        n_estimators=100, max_depth=6, learning_rate=0.1,
        scale_pos_weight=len(X_smote_combined_final[y_smote_combined_final==0]) /
                        len(X_smote_combined_final[y_smote_combined_final==1]),
        random_state=42, n_jobs=-1, verbosity=0
    )
    xgb_smote_model.fit(X_smote_combined_final, y_smote_combined_final)
    print("[OK] XGBoost trained on real + SMOTE synthetic data")
    
    # =========================================================================
    # STEP 7: ADAPTIVE FEEDBACK LOOP
    # =========================================================================
    print_header("STEP 7: ADAPTIVE FEEDBACK LOOP")
    
    # Use VAE-based model for adaptive loop
    feedback_loop = AdaptiveFeedbackLoop(
        xgb_vae_model, constraint_validator, vae_gen
    )
    
    X_adaptive, y_adaptive = feedback_loop.run_adaptive_loop(
        X_vae_combined_final, y_vae_combined_final,
        X_test, y_test,
        n_iterations=3,
        confidence_threshold=0.65,
        n_per_sample=3
    )
    
    # Train final adaptive model
    print("\nTraining final XGBoost model with adaptive synthetic data:")
    xgb_adaptive_model = __import__('xgboost').XGBClassifier(
        n_estimators=100, max_depth=6, learning_rate=0.1,
        scale_pos_weight=len(X_adaptive[y_adaptive==0]) / len(X_adaptive[y_adaptive==1]),
        random_state=42, n_jobs=-1, verbosity=0
    )
    xgb_adaptive_model.fit(X_adaptive, y_adaptive)
    print("[OK] XGBoost trained on adaptive synthetic data")
    
    feedback_loop.print_summary()
    
    # =========================================================================
    # STEP 8: COMPREHENSIVE EVALUATION
    # =========================================================================
    print_header("STEP 8: COMPREHENSIVE EVALUATION")
    
    evaluator = SyntheticDataEvaluator(loader.feature_names, 
                                       scaler=loader.get_scaler())
    
    # Statistical similarity
    print("\n--- VAE Synthetic Data ---")
    avg_ks_vae, ks_per_feature_vae = evaluator.statistical_similarity(
        X_train, X_vae_filtered, verbose=True
    )
    
    print("\n--- SMOTE Synthetic Data ---")
    avg_ks_smote, ks_per_feature_smote = evaluator.statistical_similarity(
        X_train, X_smote_filtered, verbose=True
    )
    
    # Model performance comparison
    print("\n" + "=" * 80)
    print("MODEL PERFORMANCE COMPARISON")
    print("=" * 80)
    
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
    
    def evaluate_model(model, X_test, y_test, name):
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc = roc_auc_score(y_test, y_proba)
        
        print(f"\n{name}:")
        print(f"  Accuracy:  {acc:.4f}")
        print(f"  F1-Score:  {f1:.4f}")
        print(f"  ROC-AUC:   {roc:.4f}")
        
        return acc, f1, roc
    
    baseline_results = evaluate_model(baseline_xgb, X_test, y_test, "Baseline (Real Data Only)")
    vae_results = evaluate_model(xgb_vae_model, X_test, y_test, "With VAE Synthetic Data")
    smote_results = evaluate_model(xgb_smote_model, X_test, y_test, "With SMOTE Synthetic Data")
    adaptive_results = evaluate_model(xgb_adaptive_model, X_test, y_test, "With Adaptive Synthetic Data")
    
    # =========================================================================
    # STEP 9: VISUALIZATION
    # =========================================================================
    print_header("STEP 9: VISUALIZATION")
    
    # Create output directory
    os.makedirs("outputs", exist_ok=True)
    
    # Distribution comparison
    fig_dist = evaluator.plot_distribution_comparison(X_train, X_vae_filtered, n_features=6)
    fig_dist.savefig("outputs/distribution_comparison.png", dpi=300, bbox_inches='tight')
    print("\n[OK] Saved: distribution_comparison.png")
    plt.close(fig_dist)
    
    # KS Statistics
    fig_ks = evaluator.plot_ks_statistics(ks_per_feature_vae)
    fig_ks.savefig("outputs/ks_statistics.png", dpi=300, bbox_inches='tight')
    print("[OK] Saved: ks_statistics.png")
    plt.close(fig_ks)
    
    # Adaptive feedback convergence
    fig_convergence = feedback_loop.plot_convergence()
    if fig_convergence:
        fig_convergence.savefig("outputs/adaptive_feedback_convergence.png", dpi=300, bbox_inches='tight')
        print("[OK] Saved: adaptive_feedback_convergence.png")
        plt.close(fig_convergence)
    
    # Performance comparison
    fig_perf = evaluator.plot_performance_comparison({
        'baseline_accuracy': baseline_results[0],
        'baseline_f1': baseline_results[1],
        'baseline_roc_auc': baseline_results[2],
        'synthetic_accuracy': adaptive_results[0],
        'synthetic_f1': adaptive_results[1],
        'synthetic_roc_auc': adaptive_results[2]
    })
    fig_perf.savefig("outputs/model_performance_comparison.png", dpi=300, bbox_inches='tight')
    print("[OK] Saved: model_performance_comparison.png")
    plt.close(fig_perf)
    
    # =========================================================================
    # STEP 10: SAVE SYNTHETIC DATA
    # =========================================================================
    print_header("STEP 10: SAVE SYNTHETIC DATA")
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    vae_filepath = save_synthetic_data(X_vae_filtered, y_vae_filtered, "outputs")
    vae_filepath_renamed = vae_filepath.replace(
        f"synthetic_data_{timestamp}.csv",
        f"synthetic_data_VAE_{timestamp}.csv"
    )
    
    import os as os_module
    if os_module.path.exists(vae_filepath):
        os_module.rename(vae_filepath, vae_filepath_renamed)
        vae_filepath = vae_filepath_renamed
    
    smote_filepath = save_synthetic_data(X_smote_filtered, y_smote_filtered, "outputs")
    smote_filepath_renamed = smote_filepath.replace(
        f"synthetic_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        f"synthetic_data_SMOTE_{timestamp}.csv"
    )
    
    # Quick fix: just rename the original file
    import time
    time.sleep(0.1)
    smote_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    smote_temp = os.path.join("outputs", f"synthetic_data_{smote_timestamp}.csv")
    smote_final = os.path.join("outputs", f"synthetic_data_SMOTE_{smote_timestamp}.csv")
    if os_module.path.exists(smote_temp):
        os_module.rename(smote_temp, smote_final)
        smote_filepath = smote_final
    
    adaptive_filepath = save_synthetic_data(X_adaptive[len(X_train):], 
                                           y_adaptive[len(X_train):], "outputs")
    time.sleep(0.1)
    adaptive_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    adaptive_temp = os.path.join("outputs", f"synthetic_data_{adaptive_timestamp}.csv")
    adaptive_final = os.path.join("outputs", f"synthetic_data_Adaptive_{adaptive_timestamp}.csv")
    if os_module.path.exists(adaptive_temp):
        os_module.rename(adaptive_temp, adaptive_final)
        adaptive_filepath = adaptive_final
    
    combined_filepath = save_combined_data(X_train, y_train, X_vae_filtered, 
                                          y_vae_filtered, "outputs")
    
    # =========================================================================
    # FINAL SUMMARY
    # =========================================================================
    print_header("PIPELINE COMPLETE - FINAL SUMMARY")
    
    print(f"\n{'DATASET STATISTICS':^80}")
    print("-" * 80)
    print(f"  Original training samples: {len(X_train)}")
    print(f"    - Disease cases: {np.sum(y_train == 1)}")
    print(f"    - Healthy cases: {np.sum(y_train == 0)}")
    print(f"  Number of biomarkers: {X_train.shape[1]}")
    print(f"  Test set size: {len(X_test)}")
    
    print(f"\n{'SYNTHETIC DATA GENERATED':^80}")
    print("-" * 80)
    print(f"  VAE synthetic samples: {len(X_vae_filtered)}")
    print(f"  SMOTE synthetic samples: {len(X_smote_filtered)}")
    print(f"  Adaptive synthetic samples: {len(X_adaptive) - len(X_train)}")
    print(f"  Constraint satisfaction rate: {100 * len(X_vae_filtered) / len(X_vae_only):.1f}%")
    
    print(f"\n{'MODEL PERFORMANCE COMPARISON':^80}")
    print("-" * 80)
    print(f"  {'Method':<35} {'Accuracy':<15} {'F1-Score':<15}")
    print(f"  {'-'*35} {'-'*15} {'-'*15}")
    print(f"  {'Baseline (Real Data Only)':<35} {baseline_results[0]:<15.4f} {baseline_results[1]:<15.4f}")
    print(f"  {'With VAE Synthetic':<35} {vae_results[0]:<15.4f} {vae_results[1]:<15.4f}")
    print(f"  {'With SMOTE Synthetic':<35} {smote_results[0]:<15.4f} {smote_results[1]:<15.4f}")
    print(f"  {'With Adaptive Synthetic':<35} {adaptive_results[0]:<15.4f} {adaptive_results[1]:<15.4f}")
    
    print(f"\n{'OUTPUT FILES':^80}")
    print("-" * 80)
    print(f"  [OK] Visualizations: outputs/ (PNG files)")
    print(f"  [OK] VAE synthetic data: {os.path.basename(vae_filepath)}")
    print(f"  [OK] SMOTE synthetic data: {os.path.basename(smote_filepath)}")
    print(f"  [OK] Adaptive synthetic data: {os.path.basename(adaptive_filepath)}")
    print(f"  [OK] Combined dataset: {os.path.basename(combined_filepath)}")
    
    print("\n" + "=" * 100)
    print("PROJECT COMPLETED SUCCESSFULLY!")
    print("=" * 100 + "\n")
    
    return {
        'baseline_model': baseline_xgb,
        'vae_model': xgb_vae_model,
        'smote_model': xgb_smote_model,
        'adaptive_model': xgb_adaptive_model,
        'loader': loader,
        'evaluator': evaluator,
        'constraint_validator': constraint_validator,
        'feedback_loop': feedback_loop,
        'X_test': X_test,
        'y_test': y_test
    }


if __name__ == "__main__":
    results = run_full_pipeline()
