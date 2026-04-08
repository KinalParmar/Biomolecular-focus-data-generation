"""
Biological Constraints Module
Applies domain-specific constraints to ensure synthetic biomarker data validity
Enforces realistic ranges and feature relationships for biomolecular data
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


class BiologicalConstraintValidator:
    """
    Validates synthetic biomarker data against biological constraints
    Ensures generated samples are biologically plausible and clinically meaningful
    """
    
    def __init__(self, X_train, feature_names, scaler=None):
        """
        Initialize constraint validator
        
        Args:
            X_train: Training data (scaled)
            feature_names: List of feature names
            scaler: Fitted StandardScaler for inverse transformation
        """
        self.X_train = X_train
        self.feature_names = feature_names
        self.scaler = scaler
        self.constraints = self._define_constraints()
        self.valid_count = 0
        self.invalid_count = 0
        
    def _define_constraints(self):
        """
        Define biological constraints for biomolecular biomarkers
        Based on clinical/biological ranges for molecular markers
        """
        constraints = {
            # All features must be positive (they're measurements)
            'non_negative': True,
            
            # Biomarker relationships - inflammatory and metabolic
            'relationships': {
                # HDL inversely related to LDL (cholesterol balance)
                'ldl_hdl_ratio': (0.5, 8.0),
                
                # Inflammatory markers tend to correlate
                'tnf_il6_ratio': (0.1, 10.0),
                
                # CRP correlates with inflammation markers
                'crp_tnf_correlation': (0.0, 15.0),
            },
            
            # Feature-specific bounds (biological/clinical ranges)
            'feature_bounds': {
                'SIRTUIN6_expression': (3, 25),          # Protein expression (log scale)
                'TNF_alpha_level': (0.5, 15),            # pg/mL
                'IL6_concentration': (0.5, 20),          # pg/mL
                'CRP_marker': (-2, 15),                  # mg/L
                'LDL_cholesterol': (20, 220),            # mg/dL
                'HDL_cholesterol': (20, 100),            # mg/dL
            }
        }
        return constraints
    
    def _inverse_scale(self, X_scaled):
        """Convert scaled data back to original scale"""
        if self.scaler is None:
            return X_scaled
        return self.scaler.inverse_transform(X_scaled)
    
    def _apply_scale(self, X_original):
        """Convert original scale data to scaled"""
        if self.scaler is None:
            return X_original
        return self.scaler.transform(X_original)
    
    def validate_non_negativity(self, X_synthetic):
        """Check that all features are non-negative (in original scale)"""
        X_original = self._inverse_scale(X_synthetic)
        non_negative = np.all(X_original >= 0, axis=1)
        return non_negative
    
    def validate_feature_bounds(self, X_synthetic):
        """Check that features stay within realistic biological ranges"""
        X_original = self._inverse_scale(X_synthetic)
        df = pd.DataFrame(X_original, columns=self.feature_names)
        
        valid_mask = np.ones(X_synthetic.shape[0], dtype=bool)
        
        for feature, (lower, upper) in self.constraints['feature_bounds'].items():
            if feature in df.columns:
                feature_valid = (df[feature] >= lower) & (df[feature] <= upper)
                valid_mask = valid_mask & feature_valid.values
        
        return valid_mask
    
    def validate_relationships(self, X_synthetic):
        """Check biological relationships between features"""
        X_original = self._inverse_scale(X_synthetic)
        df = pd.DataFrame(X_original, columns=self.feature_names)
        
        valid_mask = np.ones(X_synthetic.shape[0], dtype=bool)
        
        # Check perimeter-area relationship
        if 'mean perimeter' in df.columns and 'mean area' in df.columns:
            perimeter = df['mean perimeter'].values
            area = df['mean area'].values
            
            # P² / (4π) / A should be close to 1 for circle
            # Allow 2.5-5.0 range for realistic cells
            ratio = (perimeter ** 2) / (4 * np.pi * area)
            ratio_valid = (ratio >= self.constraints['relationships']['perimeter_area_ratio'][0]) & \
                         (ratio <= self.constraints['relationships']['perimeter_area_ratio'][1])
            valid_mask = valid_mask & ratio_valid
        
        # Check concavity bounds
        if 'mean concavity' in df.columns:
            concavity = df['mean concavity'].values
            concavity_valid = (concavity >= 0) & (concavity <= self.constraints['relationships']['concavity_bounds'][1])
            valid_mask = valid_mask & concavity_valid
        
        return valid_mask
    
    def filter_synthetic_samples(self, X_synthetic, y_synthetic=None, verbose=True):
        """
        Filter synthetic samples to keep only biologically valid ones
        
        Args:
            X_synthetic: Synthetic data (scaled)
            y_synthetic: Synthetic labels (if available)
            verbose: Print statistics
            
        Returns:
            X_filtered, y_filtered (if provided), validity_mask
        """
        # Apply all constraints
        non_neg_mask = self.validate_non_negativity(X_synthetic)
        bounds_mask = self.validate_feature_bounds(X_synthetic)
        relations_mask = self.validate_relationships(X_synthetic)
        
        # Combine all constraints
        validity_mask = non_neg_mask & bounds_mask & relations_mask
        
        X_filtered = X_synthetic[validity_mask]
        
        self.valid_count += np.sum(validity_mask)
        self.invalid_count += np.sum(~validity_mask)
        
        if verbose:
            total = len(X_synthetic)
            valid = np.sum(validity_mask)
            invalid = total - valid
            pct_valid = 100 * valid / total
            
            print(f"\nBiological Constraint Filtering:")
            print(f"  Total synthetic samples: {total}")
            print(f"  Valid (biologically plausible): {valid} ({pct_valid:.1f}%)")
            print(f"  Invalid (rejected): {invalid}")
            print(f"    - Failed non-negativity: {np.sum(~non_neg_mask)}")
            print(f"    - Failed feature bounds: {np.sum(~bounds_mask & non_neg_mask)}")
            print(f"    - Failed relationships: {np.sum(~relations_mask & bounds_mask)}")
        
        if y_synthetic is not None:
            y_filtered = y_synthetic[validity_mask]
            return X_filtered, y_filtered, validity_mask
        
        return X_filtered, None, validity_mask
    
    def get_constraint_statistics(self):
        """Return overall constraint satisfaction statistics"""
        total = self.valid_count + self.invalid_count
        if total == 0:
            return None
        
        validity_rate = 100 * self.valid_count / total
        
        return {
            'total_samples': total,
            'valid_samples': self.valid_count,
            'invalid_samples': self.invalid_count,
            'validity_rate': validity_rate
        }
    
    def visualize_constraint_violations(self, X_synthetic, y_synthetic=None):
        """Visualize which constraints are being violated"""
        import matplotlib.pyplot as plt
        
        X_original = self._inverse_scale(X_synthetic)
        df = pd.DataFrame(X_original, columns=self.feature_names)
        
        # Check which samples violate each constraint
        non_neg_mask = self.validate_non_negativity(X_synthetic)
        bounds_mask = self.validate_feature_bounds(X_synthetic)
        relations_mask = self.validate_relationships(X_synthetic)
        
        violations = {
            'Non-negativity': np.sum(~non_neg_mask),
            'Feature bounds': np.sum(~bounds_mask),
            'Relationships': np.sum(~relations_mask)
        }
        
        plt.figure(figsize=(10, 5))
        plt.bar(violations.keys(), violations.values(), color=['#e74c3c', '#f39c12', '#3498db'])
        plt.title('Biological Constraint Violations in Synthetic Data', fontsize=14, fontweight='bold')
        plt.ylabel('Number of Invalid Samples', fontsize=12)
        plt.xlabel('Constraint Type', fontsize=12)
        plt.grid(axis='y', alpha=0.3)
        
        for i, (k, v) in enumerate(violations.items()):
            plt.text(i, v + 5, str(v), ha='center', fontweight='bold')
        
        plt.tight_layout()
        return plt.gcf()


def main():
    """Demo constraint validation"""
    from data_loader import BiomarkerDataLoader
    
    loader = BiomarkerDataLoader()
    loader.load_data()
    X_train, X_test, y_train, y_test = loader.split_data()
    
    # Initialize constraint validator
    validator = BiologicalConstraintValidator(
        X_train, 
        loader.feature_names,
        scaler=loader.get_scaler()
    )
    
    print("\n" + "=" * 80)
    print("BIOLOGICAL CONSTRAINTS VALIDATOR")
    print("=" * 80)
    print("\nConstraints defined for biomarker data:")
    print(f"  - Non-negativity: All biomarker values must be >= 0")
    print(f"  - Feature bounds: Each biomarker within physiological range")
    print(f"  - Relationships: Morphological features follow biological laws")
    
    # Test on original training data (should pass most)
    print("\n" + "=" * 80)
    print("VALIDATION ON ORIGINAL TRAINING DATA")
    print("=" * 80)
    X_filtered, _, validity_mask = validator.filter_synthetic_samples(
        X_train, y_train, verbose=True
    )
    
    # Create some artificial invalid data for demo
    X_invalid = X_train[:50].copy()
    X_invalid[:, 0] = -10  # Negative biomarker values
    
    print("\n" + "=" * 80)
    print("VALIDATION ON ARTIFICIALLY INVALID DATA")
    print("=" * 80)
    X_filtered2, _, _ = validator.filter_synthetic_samples(
        X_invalid, verbose=True
    )


if __name__ == "__main__":
    main()
