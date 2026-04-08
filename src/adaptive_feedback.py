"""
Adaptive Feedback Loop Module
Implements iterative synthetic data generation based on model misclassifications
Focuses on hard-to-classify and low-confidence predictions
"""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
import matplotlib.pyplot as plt


class AdaptiveFeedbackLoop:
    """
    Adaptive feedback loop for improving rare disease prediction
    Iteratively identifies hard-to-classify samples and generates tailored synthetic data
    """
    
    def __init__(self, model, constraint_validator, synthetic_generator, random_state=42):
        """
        Initialize adaptive feedback loop
        
        Args:
            model: Trained classifier
            constraint_validator: BiologicalConstraintValidator instance
            synthetic_generator: VAEGenerator or SMOTEGenerator instance
        """
        self.model = model
        self.validator = constraint_validator
        self.generator = synthetic_generator
        self.random_state = random_state
        
        self.iteration_history = []
        self.performance_history = []
        self.synthetic_samples_per_iteration = []
        
    def identify_hard_samples(self, X_data, y_true, confidence_threshold=0.65,
                             focus_on_minority=True):
        """
        Identify hard-to-classify samples (low confidence or misclassified)
        
        Args:
            X_data: Feature data
            y_true: True labels
            confidence_threshold: Confidence threshold for "hard" samples
            focus_on_minority: Prioritize minority class (disease)
            
        Returns:
            hard_indices: Indices of hard-to-classify samples
            hard_samples: The actual hard samples
            hard_labels: Their true labels
        """
        # Get predictions and confidence
        y_pred = self.model.predict(X_data)
        y_proba = self.model.predict_proba(X_data)
        confidence = np.max(y_proba, axis=1)
        
        # Find misclassified samples
        misclassified = y_pred != y_true
        
        # Find low-confidence predictions
        low_confidence = confidence < confidence_threshold
        
        # Combine criteria
        hard_mask = misclassified | low_confidence
        
        # If focus on minority, prioritize disease cases
        if focus_on_minority:
            minority_hard = hard_mask & (y_true == 1)
            if np.sum(minority_hard) > 0:
                hard_mask = minority_hard
        
        hard_indices = np.where(hard_mask)[0]
        hard_samples = X_data[hard_indices]
        hard_labels = y_true[hard_indices]
        
        return hard_indices, hard_samples, hard_labels
    
    def generate_targeted_synthetic(self, hard_samples, hard_labels, n_per_sample=3,
                                   perturb_factor=0.1):
        """
        Generate synthetic samples around hard-to-classify regions
        
        Args:
            hard_samples: Hard samples to use as anchors
            hard_labels: Their labels
            n_per_sample: Number of synthetic samples per hard sample
            perturb_factor: Amount to perturb from hard samples
            
        Returns:
            X_synthetic: Generated synthetic samples
            y_synthetic: Their labels
        """
        X_synthetic_list = []
        y_synthetic_list = []
        
        np.random.seed(self.random_state)
        
        for sample, label in zip(hard_samples, hard_labels):
            # Generate perturbed versions
            for _ in range(n_per_sample):
                # Random perturbation
                noise = np.random.normal(0, perturb_factor, sample.shape)
                synthetic_sample = sample + noise
                
                X_synthetic_list.append(synthetic_sample)
                y_synthetic_list.append(label)
        
        X_synthetic = np.array(X_synthetic_list)
        y_synthetic = np.array(y_synthetic_list)
        
        return X_synthetic, y_synthetic
    
    def run_iteration(self, X_combined, y_combined, X_test, y_test,
                     confidence_threshold=0.65, n_per_sample=3):
        """
        Run one iteration of adaptive feedback
        
        Args:
            X_combined: Current combined training data
            y_combined: Current labels
            X_test: Test data
            y_test: Test labels
            confidence_threshold: Threshold for hard samples
            n_per_sample: Samples to generate per hard case
            
        Returns:
            X_new_combined: Updated training data
            y_new_combined: Updated labels
            metrics: Performance metrics
        """
        print("\n" + "-" * 80)
        print("ADAPTIVE FEEDBACK ITERATION")
        print("-" * 80)
        
        # Measure current performance
        y_pred_test = self.model.predict(X_test)
        acc_before = accuracy_score(y_test, y_pred_test)
        f1_before = f1_score(y_test, y_pred_test)
        
        print(f"Current Test Accuracy: {acc_before:.4f}")
        print(f"Current Test F1-Score: {f1_before:.4f}")
        
        # Identify hard samples
        hard_idx, hard_samples, hard_labels = self.identify_hard_samples(
            X_combined, y_combined, confidence_threshold=confidence_threshold
        )
        
        n_hard = len(hard_idx)
        print(f"Hard-to-classify samples identified: {n_hard}")
        
        if n_hard == 0:
            print("No hard samples found - model converged!")
            return X_combined, y_combined, None
        
        # Generate targeted synthetic data
        X_new_synthetic, y_new_synthetic = self.generate_targeted_synthetic(
            hard_samples, hard_labels, n_per_sample=n_per_sample
        )
        
        # Filter through biological constraints
        X_filtered, y_filtered, _ = self.validator.filter_synthetic_samples(
            X_new_synthetic, y_new_synthetic, verbose=True
        )
        
        if len(X_filtered) == 0:
            print("No valid synthetic samples passed constraints")
            return X_combined, y_combined, None
        
        # Combine with existing data
        X_new_combined = np.vstack([X_combined, X_filtered])
        y_new_combined = np.hstack([y_combined, y_filtered])
        
        # Retrain model
        self.model.fit(X_new_combined, y_new_combined)
        
        # Measure new performance
        y_pred_test_new = self.model.predict(X_test)
        acc_after = accuracy_score(y_test, y_pred_test_new)
        f1_after = f1_score(y_test, y_pred_test_new)
        
        improvement_acc = acc_after - acc_before
        improvement_f1 = f1_after - f1_before
        
        print(f"\nAfter generating {len(X_filtered)} synthetic samples:")
        print(f"  New Accuracy: {acc_after:.4f} (Change: {improvement_acc:+.4f})")
        print(f"  New F1-Score: {f1_after:.4f} (Change: {improvement_f1:+.4f})")
        
        metrics = {
            'accuracy_before': acc_before,
            'accuracy_after': acc_after,
            'f1_before': f1_before,
            'f1_after': f1_after,
            'hard_samples': n_hard,
            'synthetic_generated': len(X_filtered)
        }
        
        return X_new_combined, y_new_combined, metrics
    
    def run_adaptive_loop(self, X_train, y_train, X_test, y_test, 
                         n_iterations=5, confidence_threshold=0.65, n_per_sample=3):
        """
        Run full adaptive feedback loop
        
        Args:
            X_train: Initial training data
            y_train: Initial labels
            X_test: Test data
            y_test: Test labels
            n_iterations: Number of iterations
            confidence_threshold: Threshold for hard samples
            n_per_sample: Samples per hard case
            
        Returns:
            X_final: Final training data
            y_final: Final labels
            history: Iteration history
        """
        print("\n" + "=" * 80)
        print("ADAPTIVE FEEDBACK LOOP FOR RARE DISEASE PREDICTION")
        print("=" * 80)
        print(f"Running {n_iterations} iterations of adaptive synthesis")
        
        X_current = X_train.copy()
        y_current = y_train.copy()
        
        for iteration in range(n_iterations):
            print(f"\n{'=' * 80}")
            print(f"ITERATION {iteration + 1}/{n_iterations}")
            print(f"{'=' * 80}")
            print(f"Current training set size: {len(X_current)}")
            
            # Run iteration
            X_current, y_current, metrics = self.run_iteration(
                X_current, y_current, X_test, y_test,
                confidence_threshold=confidence_threshold,
                n_per_sample=n_per_sample
            )
            
            if metrics is not None:
                self.performance_history.append(metrics)
                self.synthetic_samples_per_iteration.append(metrics['synthetic_generated'])
            else:
                print("Stopping early - model converged or no valid samples")
                break
        
        print("\n" + "=" * 80)
        print("ADAPTIVE FEEDBACK LOOP COMPLETED")
        print("=" * 80)
        
        return X_current, y_current
    
    def plot_convergence(self):
        """Plot performance improvement over iterations"""
        if not self.performance_history:
            print("No iterations completed yet")
            return None
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Accuracy improvement
        accuracies_before = [m['accuracy_before'] for m in self.performance_history]
        accuracies_after = [m['accuracy_after'] for m in self.performance_history]
        iterations = range(1, len(self.performance_history) + 1)
        
        axes[0, 0].plot(iterations, accuracies_before, 'o--', label='Before', 
                       linewidth=2, markersize=8, color='#e74c3c')
        axes[0, 0].plot(iterations, accuracies_after, 's-', label='After',
                       linewidth=2, markersize=8, color='#27ae60')
        axes[0, 0].set_title('Test Accuracy per Iteration', fontweight='bold')
        axes[0, 0].set_xlabel('Iteration')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(alpha=0.3)
        
        # F1-Score improvement
        f1_before = [m['f1_before'] for m in self.performance_history]
        f1_after = [m['f1_after'] for m in self.performance_history]
        
        axes[0, 1].plot(iterations, f1_before, 'o--', label='Before',
                       linewidth=2, markersize=8, color='#e74c3c')
        axes[0, 1].plot(iterations, f1_after, 's-', label='After',
                       linewidth=2, markersize=8, color='#27ae60')
        axes[0, 1].set_title('F1-Score per Iteration', fontweight='bold')
        axes[0, 1].set_xlabel('Iteration')
        axes[0, 1].set_ylabel('F1-Score')
        axes[0, 1].legend()
        axes[0, 1].grid(alpha=0.3)
        
        # Hard samples and synthetic generated
        hard_samples = [m['hard_samples'] for m in self.performance_history]
        synthetic_gen = [m['synthetic_generated'] for m in self.performance_history]
        
        axes[1, 0].bar(np.array(iterations) - 0.2, hard_samples, width=0.4,
                      label='Hard Samples', color='#f39c12', alpha=0.8)
        axes[1, 0].bar(np.array(iterations) + 0.2, synthetic_gen, width=0.4,
                      label='Synthetic Generated', color='#3498db', alpha=0.8)
        axes[1, 0].set_title('Hard Samples & Synthetic Generation', fontweight='bold')
        axes[1, 0].set_xlabel('Iteration')
        axes[1, 0].set_ylabel('Count')
        axes[1, 0].legend()
        axes[1, 0].grid(axis='y', alpha=0.3)
        
        # Cumulative improvement
        acc_improvement = np.array(accuracies_after) - np.array(accuracies_before)
        cumulative_improvement = np.cumsum(acc_improvement)
        
        axes[1, 1].fill_between(iterations, 0, cumulative_improvement, alpha=0.3, color='#27ae60')
        axes[1, 1].plot(iterations, cumulative_improvement, 'o-', linewidth=2, 
                       markersize=8, color='#27ae60')
        axes[1, 1].set_title('Cumulative Accuracy Improvement', fontweight='bold')
        axes[1, 1].set_xlabel('Iteration')
        axes[1, 1].set_ylabel('Total Improvement')
        axes[1, 1].grid(alpha=0.3)
        axes[1, 1].axhline(y=0, color='k', linestyle='-', linewidth=0.5)
        
        plt.tight_layout()
        return fig
    
    def print_summary(self):
        """Print summary of adaptive feedback process"""
        if not self.performance_history:
            print("No iterations completed")
            return
        
        print("\n" + "=" * 80)
        print("ADAPTIVE FEEDBACK SUMMARY")
        print("=" * 80)
        
        first = self.performance_history[0]
        last = self.performance_history[-1]
        
        acc_improvement = last['accuracy_after'] - first['accuracy_before']
        f1_improvement = last['f1_after'] - first['f1_before']
        total_synthetic = sum(self.synthetic_samples_per_iteration)
        
        print(f"\nPerformance Improvement:")
        print(f"  Accuracy: {first['accuracy_before']:.4f} -> {last['accuracy_after']:.4f} " +
              f"(Change: {acc_improvement:+.4f})")
        print(f"  F1-Score: {first['f1_before']:.4f} -> {last['f1_after']:.4f} " +
              f"(Change: {f1_improvement:+.4f})")
        
        print(f"\nSynthetic Data Generated:")
        print(f"  Total iterations: {len(self.performance_history)}")
        print(f"  Total synthetic samples: {total_synthetic}")
        print(f"  Average per iteration: {total_synthetic / len(self.performance_history):.0f}")


def main():
    """Demo adaptive feedback loop"""
    from data_loader import BiomarkerDataLoader
    from baseline_model import BaselineModel
    from biological_constraints import BiologicalConstraintValidator
    from synthetic_data_generator import VAEGenerator
    
    loader = BiomarkerDataLoader()
    loader.load_data()
    X_train, X_test, y_train, y_test = loader.split_data()
    
    # Train baseline
    baseline = BaselineModel()
    baseline.train_xgboost(X_train, y_train)
    
    # Setup components
    validator = BiologicalConstraintValidator(X_train, loader.feature_names, 
                                             scaler=loader.get_scaler())
    
    vae_gen = VAEGenerator(input_dim=X_train.shape[1])
    vae_gen.train(X_train, y_train, epochs=30, verbose=False)
    
    # Run adaptive loop
    feedback_loop = AdaptiveFeedbackLoop(baseline.xgb_model, validator, vae_gen)
    X_final, y_final = feedback_loop.run_adaptive_loop(
        X_train, y_train, X_test, y_test, n_iterations=3
    )
    
    feedback_loop.print_summary()


if __name__ == "__main__":
    main()
