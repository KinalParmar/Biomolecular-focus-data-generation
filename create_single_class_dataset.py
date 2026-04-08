import pandas as pd
import numpy as np

# Create a test dataset with ONLY 1 class (all samples labeled 0)
np.random.seed(42)

n_samples = 50
n_features = 6

feature_names = [
    'SIRTUIN6_expression',
    'TNF_alpha_level',
    'IL6_concentration',
    'CRP_marker',
    'LDL_cholesterol',
    'HDL_cholesterol'
]

# Generate test data - ALL with class 0
X = np.random.normal(loc=[10, 5, 8, 5, 120, 50], scale=[2, 1.5, 2, 1.5, 20, 10], size=(n_samples, 6))

df = pd.DataFrame(X, columns=feature_names)
df['Label'] = 0  # ALL samples are class 0

# Save to CSV
output_file = "data/single_class_test.csv"
df.to_csv(output_file, index=False)

print(f"✅ Created single-class test dataset: {output_file}")
print(f"   Samples: {len(df)}")
print(f"   Features: {len(feature_names)}")
print(f"   Classes: ONLY {df['Label'].unique().tolist()} (ALL SAME CLASS)")
print(f"\nThis should now work perfectly with the updated app!")
print(f"The app will auto-generate a second class with ~50% synthetic samples.")
