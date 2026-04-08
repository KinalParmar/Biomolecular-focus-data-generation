import pandas as pd
import numpy as np

# Create a realistic biomarker dataset
np.random.seed(42)

# Number of samples per class
n_control = 50  # Healthy controls
n_disease = 50  # Disease cases

# Feature names (realistic proteomics/biomarker features)
feature_names = [
    'SIRTUIN6_expression',
    'TNF_alpha_level',
    'IL6_concentration',
    'CRP_marker',
    'LDL_cholesterol',
    'HDL_cholesterol'
]

# Generate disease samples (Class 1)
disease_data = np.random.normal(
    loc=[15.2, 8.5, 12.3, 8.7, 180, 35],  # Disease means
    scale=[2.1, 1.8, 2.5, 2.2, 25, 8],     # Disease stds
    size=(n_disease, 6)
)
disease_labels = np.ones(n_disease, dtype=int)

# Generate control samples (Class 0)  
control_data = np.random.normal(
    loc=[8.5, 3.2, 4.1, 2.1, 100, 55],    # Control means
    scale=[1.8, 1.2, 1.8, 1.5, 20, 12],    # Control stds
    size=(n_control, 6)
)
control_labels = np.zeros(n_control, dtype=int)

# Combine into single dataset
X = np.vstack([control_data, disease_data])
y = np.concatenate([control_labels, disease_labels])

# Create DataFrame
df = pd.DataFrame(X, columns=feature_names)
df['Label'] = y

# Shuffle
shuffle_idx = np.random.permutation(len(df))
df = df.iloc[shuffle_idx].reset_index(drop=True)

# Save to CSV
output_file = "data/test_biomarkers.csv"
df.to_csv(output_file, index=False)

print(f"✅ Created test dataset: {output_file}")
print(f"   Samples: {len(df)}")
print(f"   Features: {len(feature_names)}")
print(f"   Classes: Control (0)={sum(y==0)}, Disease (1)={sum(y==1)}")
print(f"\nFirst 5 rows:")
print(df.head())
print(f"\nClass distribution:\n{df['Label'].value_counts().sort_index()}")
