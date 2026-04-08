"""
Data Loader Module
Loads biomolecular dataset from CSV
Focuses on molecular markers and health indicators
"""

import numpy as np
import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

class BiomarkerDataLoader:
    """
    Load and preprocess biomolecular dataset from CSV
    Treats molecular markers as biomarker measurements
    """
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.X = None
        self.y = None
        self.feature_names = None
        self.scaler = StandardScaler()
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
    def load_data(self, data_path=None):
        """Load biomolecular dataset from CSV file"""
        
        # Default path if not provided
        if data_path is None:
            # Try to find the file relative to current directory
            possible_paths = [
                'data/test_biomarkers.csv',
                './data/test_biomarkers.csv',
                '../data/test_biomarkers.csv',
            ]
            
            for path in possible_paths:
                if os.path.exists(path):
                    data_path = path
                    break
            
            if data_path is None:
                raise FileNotFoundError(
                    "Could not find test_biomarkers.csv. Checked: " + 
                    ", ".join(possible_paths)
                )
        
        # Load CSV
        df = pd.read_csv(data_path)
        
        # Extract features and labels
        # Last column is assumed to be the label
        self.feature_names = df.columns[:-1].tolist()
        self.X = df[self.feature_names].values.astype(np.float32)
        self.y = df[df.columns[-1]].values.astype(np.int32)
        
        print("=" * 80)
        print("BIOMOLECULAR DATASET LOADED")
        print("=" * 80)
        print(f"\nDataset Shape: {self.X.shape}")
        print(f"Samples: {self.X.shape[0]}, Biomarkers/Features: {self.X.shape[1]}")
        print(f"\nTarget Variable: Health Status")
        print(f"  - 0: Healthy/Normal")
        print(f"  - 1: Disease/Abnormal")
        
        return self.X, self.y
    
    def get_feature_description(self):
        """Return biomolecular feature descriptions"""
        descriptions = {
            'SIRTUIN6_expression': 'SIRTUIN6 protein expression level (antiaging biomarker)',
            'TNF_alpha_level': 'Tumor necrosis factor-alpha concentration (inflammation marker)',
            'IL6_concentration': 'Interleukin-6 concentration (inflammatory cytokine)',
            'CRP_marker': 'C-Reactive Protein level (acute phase response biomarker)',
            'LDL_cholesterol': 'Low-density lipoprotein cholesterol (cardiovascular marker)',
            'HDL_cholesterol': 'High-density lipoprotein cholesterol (protective marker)',
        }
        return descriptions
    
    def explore_data(self):
        """Basic exploratory analysis"""
        print("\n" + "=" * 80)
        print("DATA EXPLORATION")
        print("=" * 80)
        
        # Class distribution
        unique, counts = np.unique(self.y, return_counts=True)
        print("\nClass Distribution (IMBALANCE PROBLEM):")
        for label, count in zip(unique, counts):
            pct = 100 * count / len(self.y)
            status = "Healthy (Class 0)" if label == 0 else "Disease (Class 1)"
            print(f"  {status}: {count} samples ({pct:.1f}%)")
        
        # Basic statistics
        print("\n" + "-" * 80)
        print("Feature Statistics (All Biomarkers):")
        print("-" * 80)
        df_stats = pd.DataFrame(self.X, columns=self.feature_names)
        print(df_stats.describe())
        
        return df_stats
    
    def split_data(self, test_size=0.2):
        """Split data into train and test sets"""
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=test_size, random_state=self.random_state,
            stratify=self.y  # Maintains class distribution
        )
        
        # Scale the data
        self.X_train = self.scaler.fit_transform(self.X_train)
        self.X_test = self.scaler.transform(self.X_test)
        
        print("\n" + "=" * 80)
        print("DATA SPLIT & SCALING")
        print("=" * 80)
        print(f"Training Set: {self.X_train.shape[0]} samples")
        print(f"Test Set: {self.X_test.shape[0]} samples")
        print(f"Features Scaled using StandardScaler (mean=0, std=1)")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def get_scaled_data(self):
        """Return scaled training and test data"""
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def get_unscaled_data(self):
        """Return unscaled original data"""
        return self.X, self.y
    
    def get_scaler(self):
        """Return fitted scaler for transformations"""
        return self.scaler


def main():
    """Demo data loading"""
    loader = BiomarkerDataLoader()
    loader.load_data()
    df = loader.explore_data()
    
    # Show feature descriptions
    print("\n" + "=" * 80)
    print("BIOMARKER DESCRIPTIONS (Sample)")
    print("=" * 80)
    descriptions = loader.get_feature_description()
    for feat, desc in descriptions.items():
        print(f"  {feat}: {desc}")
    
    loader.split_data()
    

if __name__ == "__main__":
    main()
