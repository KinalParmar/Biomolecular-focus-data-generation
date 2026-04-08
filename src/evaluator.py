"""
Evaluation Module
Evaluates synthetic biomarker data across multiple dimensions:
- Statistical similarity (distribution comparison)
- Biological validity (constraint satisfaction)
- Predictive utility (model performance)
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, roc_auc_score, mean_absolute_error)
import matplotlib.pyplot as plt
import seaborn as sns


class SyntheticDataEvaluator:
    """
    Multi-dimensional evaluation of synthetic biomarker data
    """
    
    def __init__(self, feature_names, scaler=None):
        self.feature_names = feature_names
        self.scaler = scaler
        self.evaluation_results = {}
    
    def _inverse_scale(self, X_scaled):
        """Convert scaled data back to original scale"""
        if self.scaler is None:
            return X_scaled
        return self.scaler.inverse_transform(X_scaled)
    
    # ===================== STATISTICAL SIMILARITY ======================
    
    def compare_distributions(self, X_real, X_synthetic, feature_idx=0, 
                             visualization=True):
        """
        Compare distribution of a feature between real and synthetic data
        Using Kolmogorov-Smirnov test
        """
        X_real_orig = self._inverse_scale(X_real)
        X_synthetic_orig = self._inverse_scale(X_synthetic)
        
        real_feature = X_real_orig[:, feature_idx]
        synthetic_feature = X_synthetic_orig[:, feature_idx]
        
        # KS test
        ks_stat, ks_pvalue = stats.ks_2samp(real_feature, synthetic_feature)
        
        # Statistical summary
        real_mean = np.mean(real_feature)
        synthetic_mean = np.mean(synthetic_feature)
        real_std = np.std(real_feature)
        synthetic_std = np.std(synthetic_feature)
        
        comparison = {
            'feature': self.feature_names[feature_idx] if feature_idx < len(self.feature_names) else f'Feature {feature_idx}',
            'ks_statistic': ks_stat,
            'ks_pvalue': ks_pvalue,
            'real_mean': real_mean,
            'synthetic_mean': synthetic_mean,
            'mean_difference': abs(real_mean - synthetic_mean),
            'real_std': real_std,
            'synthetic_std': synthetic_std,
            'std_difference': abs(real_std - synthetic_std)
        }
        
        return comparison
    
    def statistical_similarity(self, X_real, X_synthetic, verbose=True):
        """
        Compute overall statistical similarity using KS test on all features
        
        Returns: Average KS statistic (lower is better, max=1)
        """
        # Handle empty synthetic data
        if X_synthetic.shape[0] == 0:
            if verbose:
                print("\nSTATISTICAL SIMILARITY: No valid synthetic data (all samples rejected)")
            return 1.0, [1.0] * X_real.shape[1]
        
        ks_statistics = []
        pvalues = []
        
        X_real_orig = self._inverse_scale(X_real)
        X_synthetic_orig = self._inverse_scale(X_synthetic)
        
        for i in range(X_real_orig.shape[1]):
            ks_stat, pval = stats.ks_2samp(X_real_orig[:, i], X_synthetic_orig[:, i])
            ks_statistics.append(ks_stat)
            pvalues.append(pval)
        
        avg_ks = np.mean(ks_statistics)
        avg_pval = np.mean(pvalues)
        
        if verbose:
            print("\nSTATISTICAL SIMILARITY (Distribution Comparison)")
            print("-" * 60)
            print(f"  Average KS Statistic: {avg_ks:.4f}")
            print(f"    => Measures max distance between distributions")
            print(f"    => Lower is better (0 = identical, 1 = completely different)")
            print(f"  Average p-value: {avg_pval:.4f}")
            print(f"    => High p-value (>0.05) suggests similar distributions")
        
        self.evaluation_results['statistical_similarity'] = {
            'avg_ks': avg_ks,
            'ks_per_feature': ks_statistics,
            'avg_pval': avg_pval
        }
        
        return avg_ks, ks_statistics
    
    # ===================== BIOLOGICAL VALIDITY ======================
    
    def biological_validity(self, X_synthetic, y_synthetic=None, 
                          constraint_validator=None, verbose=True):
        """
        Evaluate biological plausibility of synthetic data
        Using constraint satisfaction rate
        """
        validity_rate = None
        
        if constraint_validator is not None:
            X_filtered, y_filtered, validity_mask = constraint_validator.filter_synthetic_samples(
                X_synthetic, y_synthetic, verbose=False
            )
            
            validity_rate = 100 * len(X_filtered) / len(X_synthetic)
            
            if verbose:
                print("\nBIOLOGICAL VALIDITY (Constraint Satisfaction)")
                print("-" * 60)
                print(f"  Samples meeting all constraints: {len(X_filtered)}/{len(X_synthetic)}")
                print(f"  Constraint satisfaction rate: {validity_rate:.1f}%")
                print(f"    => % of synthetic samples that are biologically plausible")
        else:
            if verbose:
                print("\nBIOLOGICAL VALIDITY: No constraint validator provided")
        
        self.evaluation_results['biological_validity'] = {
            'validity_rate': validity_rate
        }
        
        return validity_rate
    
    # ===================== PREDICTIVE UTILITY ======================
    
    def evaluate_predictive_utility(self, model, X_test, y_test, 
                                   X_real_train=None, y_real_train=None,
                                   X_synthetic_train=None, y_synthetic_train=None,
                                   verbose=True):
        """
        Evaluate model performance with synthetic data
        
        Compares:
        1. Model trained only on real data
        2. Model trained on real + synthetic data
        """
        results = {}
        
        # Test set performance
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_proba)
        
        results['test_accuracy'] = accuracy
        results['test_precision'] = precision
        results['test_recall'] = recall
        results['test_f1'] = f1
        results['test_roc_auc'] = roc_auc
        
        if verbose:
            print("\nPREDICTIVE UTILITY (Model Performance)")
            print("-" * 60)
            print(f"  Test Accuracy:  {accuracy:.4f}")
            print(f"  Test Precision: {precision:.4f} (Disease detection accuracy)")
            print(f"  Test Recall:    {recall:.4f} (Disease detection rate)")
            print(f"  Test F1-Score:  {f1:.4f}")
            print(f"  Test ROC-AUC:   {roc_auc:.4f}")
        
        self.evaluation_results['predictive_utility'] = results
        
        return results
    
    def compare_baseline_vs_synthetic(self, model_baseline, model_with_synthetic,
                                     X_test, y_test, verbose=True):
        """
        Compare performance: baseline model vs model trained with synthetic data
        """
        # Baseline model
        y_pred_baseline = model_baseline.predict(X_test)
        y_proba_baseline = model_baseline.predict_proba(X_test)[:, 1]
        
        acc_baseline = accuracy_score(y_test, y_pred_baseline)
        f1_baseline = f1_score(y_test, y_pred_baseline)
        roc_baseline = roc_auc_score(y_test, y_proba_baseline)
        
        # Model with synthetic
        y_pred_synthetic = model_with_synthetic.predict(X_test)
        y_proba_synthetic = model_with_synthetic.predict_proba(X_test)[:, 1]
        
        acc_synthetic = accuracy_score(y_test, y_pred_synthetic)
        f1_synthetic = f1_score(y_test, y_pred_synthetic)
        roc_synthetic = roc_auc_score(y_test, y_proba_synthetic)
        
        # Improvements
        acc_improvement = acc_synthetic - acc_baseline
        f1_improvement = f1_synthetic - f1_baseline
        roc_improvement = roc_synthetic - roc_baseline
        
        if verbose:
            print("\n" + "=" * 60)
            print("BASELINE vs SYNTHETIC DATA COMPARISON")
            print("=" * 60)
            
            print("\nBASELINE MODEL (Real data only):")
            print(f"  Accuracy: {acc_baseline:.4f}")
            print(f"  F1-Score: {f1_baseline:.4f}")
            print(f"  ROC-AUC:  {roc_baseline:.4f}")
            
            print("\nMODEL WITH SYNTHETIC DATA:")
            print(f"  Accuracy: {acc_synthetic:.4f}")
            print(f"  F1-Score: {f1_synthetic:.4f}")
            print(f"  ROC-AUC:  {roc_synthetic:.4f}")
            
            print("\nIMPROVEMENT:")
            print(f"  Accuracy: {acc_improvement:+.4f} ({100*acc_improvement/(acc_baseline+1e-6):+.1f}%)")
            print(f"  F1-Score: {f1_improvement:+.4f} ({100*f1_improvement/(f1_baseline+1e-6):+.1f}%)")
            print(f"  ROC-AUC:  {roc_improvement:+.4f} ({100*roc_improvement/(roc_baseline+1e-6):+.1f}%)")
        
        comparison = {
            'baseline_accuracy': acc_baseline,
            'synthetic_accuracy': acc_synthetic,
            'accuracy_improvement': acc_improvement,
            'baseline_f1': f1_baseline,
            'synthetic_f1': f1_synthetic,
            'f1_improvement': f1_improvement,
            'baseline_roc_auc': roc_baseline,
            'synthetic_roc_auc': roc_synthetic,
            'roc_improvement': roc_improvement
        }
        
        return comparison
    
    # ===================== VISUALIZATION ======================
    
    def plot_distribution_comparison(self, X_real, X_synthetic, n_features=6):
        """Plot distribution comparison for multiple features"""
        X_real_orig = self._inverse_scale(X_real)
        X_synthetic_orig = self._inverse_scale(X_synthetic)
        
        n_features = min(n_features, X_real_orig.shape[1])
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        axes = axes.flatten()
        
        for i in range(n_features):
            ax = axes[i]
            
            ax.hist(X_real_orig[:, i], bins=30, alpha=0.6, label='Real', 
                   color='#3498db', density=True)
            ax.hist(X_synthetic_orig[:, i], bins=30, alpha=0.6, label='Synthetic',
                   color='#e74c3c', density=True)
            
            feature_name = self.feature_names[i] if i < len(self.feature_names) else f'Feature {i}'
            ax.set_title(f'{feature_name}', fontweight='bold')
            ax.set_xlabel('Value')
            ax.set_ylabel('Density')
            ax.legend()
            ax.grid(alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_performance_comparison(self, comparison_dict):
        """Plot performance metrics comparison"""
        metrics = ['accuracy', 'f1', 'roc_auc']
        baseline_vals = [comparison_dict['baseline_accuracy'], 
                        comparison_dict['baseline_f1'],
                        comparison_dict['baseline_roc_auc']]
        synthetic_vals = [comparison_dict['synthetic_accuracy'],
                         comparison_dict['synthetic_f1'],
                         comparison_dict['synthetic_roc_auc']]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        x = np.arange(len(metrics))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, baseline_vals, width, label='Baseline',
                      color='#3498db', alpha=0.8)
        bars2 = ax.bar(x + width/2, synthetic_vals, width, label='With Synthetic',
                      color='#27ae60', alpha=0.8)
        
        ax.set_xlabel('Metrics', fontsize=12, fontweight='bold')
        ax.set_ylabel('Score', fontsize=12, fontweight='bold')
        ax.set_title('Model Performance: Baseline vs Synthetic Data', 
                    fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(['Accuracy', 'F1-Score', 'ROC-AUC'])
        ax.legend()
        ax.set_ylim(0, 1)
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        return fig
    
    def plot_ks_statistics(self, ks_per_feature):
        """Plot KS statistics for all features"""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        x = np.arange(len(ks_per_feature))
        colors = ['#27ae60' if ks < 0.2 else '#f39c12' if ks < 0.4 else '#e74c3c' 
                 for ks in ks_per_feature]
        
        bars = ax.bar(x, ks_per_feature, color=colors, alpha=0.7)
        
        ax.axhline(y=0.2, color='r', linestyle='--', linewidth=2, label='Good threshold (0.2)')
        ax.set_xlabel('Biomarker Features', fontsize=12, fontweight='bold')
        ax.set_ylabel('KS Statistic', fontsize=12, fontweight='bold')
        ax.set_title('Distribution Similarity by Feature (KS Test)', 
                    fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for i, (bar, ks) in enumerate(zip(bars, ks_per_feature)):
            ax.text(bar.get_x() + bar.get_width()/2., ks,
                   f'{ks:.3f}', ha='center', va='bottom', fontsize=8)
        
        plt.xticks(x, [f'F{i}' for i in range(len(ks_per_feature))], fontsize=9)
        plt.tight_layout()
        return fig
    
    def generate_evaluation_report(self, X_real, X_synthetic, y_synthetic,
                                  model_baseline, model_with_synthetic,
                                  X_test, y_test, constraint_validator=None):
        """Generate comprehensive evaluation report"""
        print("\n" + "=" * 80)
        print("COMPREHENSIVE EVALUATION REPORT")
        print("=" * 80)
        
        # Statistical similarity
        self.statistical_similarity(X_real, X_synthetic, verbose=True)
        
        # Biological validity
        self.biological_validity(X_synthetic, y_synthetic, 
                               constraint_validator, verbose=True)
        
        # Predictive utility
        self.evaluate_predictive_utility(model_with_synthetic, X_test, y_test,
                                        verbose=True)
        
        # Comparison
        comparison = self.compare_baseline_vs_synthetic(
            model_baseline, model_with_synthetic, X_test, y_test, verbose=True
        )
        
        print("\n" + "=" * 80)
        print("EVALUATION COMPLETE")
        print("=" * 80)
        
        return self.evaluation_results


def main():
    """Demo evaluation"""
    from data_loader import BiomarkerDataLoader
    from baseline_model import BaselineModel
    from synthetic_data_generator import VAEGenerator
    from biological_constraints import BiologicalConstraintValidator
    
    loader = BiomarkerDataLoader()
    loader.load_data()
    X_train, X_test, y_train, y_test = loader.split_data()
    
    # Generate synthetic data
    vae_gen = VAEGenerator(input_dim=X_train.shape[1])
    vae_gen.train(X_train, y_train, epochs=30, verbose=False)
    X_vae, y_vae = vae_gen.generate_combined(X_train, y_train)
    
    X_synthetic, y_synthetic = vae_gen.get_synthetic_only()
    
    # Evaluate
    evaluator = SyntheticDataEvaluator(loader.feature_names, 
                                      scaler=loader.get_scaler())
    
    evaluator.statistical_similarity(X_train[:, :30], X_synthetic[:, :30])
    
    validator = BiologicalConstraintValidator(X_train, loader.feature_names,
                                             scaler=loader.get_scaler())
    evaluator.biological_validity(X_synthetic, y_synthetic, validator)


if __name__ == "__main__":
    main()
