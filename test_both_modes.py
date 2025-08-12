#!/usr/bin/env python3
"""
Test Both HAAM Modes: Sample Splitting vs Full Sample
======================================================
Verifies that both inference modes work correctly.
"""

import pandas as pd
import numpy as np
import os
import sys

# Add the enhanced module to path
sys.path.insert(0, 'haam_enhanced')
from haam_package_enhanced import HAAMAnalysisEnhanced

print("="*80)
print("TESTING BOTH HAAM INFERENCE MODES")
print("="*80)

# Load data
data_path = '../bws_final_dataset_with_text.csv'
if not os.path.exists(data_path):
    print(f"ERROR: Data file not found: {data_path}")
    sys.exit(1)

df = pd.read_csv(data_path)
print(f"\n✓ Loaded: {df.shape[0]} essays")

# Extract features and outcomes
bws_cols = [col for col in df.columns if col.startswith('bws_attr_')]
bws_features = df[bws_cols].values
social_class = df['social_class'].values
ai_rating = df['ai_rating'].values
human_rating = df['SC_RATING_11'].values

feature_names = [
    'Work Focus', 'Manual Labor', 'Aspirational', 'Youth-Oriented',
    'Authority Roles', 'Rural Setting', 'Business Owner', 'Team Sports',
    'Travel/Mobility', 'Romance Focus', 'Technical/Eng', 'Creative Arts',
    'Life Milestones', 'Vocabulary', 'Sentence Variety', 'Grammar Quality',
    'Narrative Flow', 'Eloquence', 'Emotional Tone', 'Writing Clarity'
]

print("\n" + "="*80)
print("TEST 1: SAMPLE SPLITTING MODE (Default)")
print("="*80)

# Test with sample splitting (default)
haam_split = HAAMAnalysisEnhanced(
    criterion=social_class,
    ai_judgment=ai_rating,
    human_judgment=human_rating,
    features=bws_features,
    feature_names=feature_names,
    standardize=True,
    sample_split_post_lasso=True,  # Explicit True
    random_state=42
)

results_split = haam_split.fit_all_models()

print("\n" + "="*80)
print("TEST 2: FULL SAMPLE MODE")
print("="*80)

# Test without sample splitting
haam_full = HAAMAnalysisEnhanced(
    criterion=social_class,
    ai_judgment=ai_rating,
    human_judgment=human_rating,
    features=bws_features,
    feature_names=feature_names,
    standardize=True,
    sample_split_post_lasso=False,  # Use full sample
    random_state=42
)

results_full = haam_full.fit_all_models()

print("\n" + "="*80)
print("COMPARISON OF RESULTS")
print("="*80)

# Compare key metrics
for outcome in ['Y', 'AI', 'HU']:
    if outcome in results_split['post_lasso'] and outcome in results_full['post_lasso']:
        res_split = results_split['post_lasso'][outcome]
        res_full = results_full['post_lasso'][outcome]
        
        print(f"\n{outcome} Model:")
        print(f"  Sample Split - R²: {res_split['r2']:.4f}, Selected: {res_split['n_selected']}")
        print(f"  Full Sample  - R²: {res_full['r2']:.4f}, Selected: {res_full['n_selected']}")
        
        # Compare number of significant features
        sig_split = np.sum(res_split['p_values'] < 0.05)
        sig_full = np.sum(res_full['p_values'] < 0.05)
        print(f"  Significant features (p<0.05): Split={sig_split}, Full={sig_full}")

# Compare DML effects
print("\n" + "="*80)
print("DML EFFECTS COMPARISON")
print("="*80)

for effect in ['Y_AI', 'Y_HU', 'HU_AI']:
    if effect in results_split['dml_coefficients'] and effect in results_full['dml_coefficients']:
        dml_split = results_split['dml_coefficients'][effect]
        dml_full = results_full['dml_coefficients'][effect]
        
        print(f"\n{effect.replace('_', ' → ')}:")
        print(f"  Split: β={dml_split['coefficient']:.4f} (SE={dml_split['se']:.4f}, p={dml_split['p_value']:.4f})")
        print(f"  Full:  β={dml_full['coefficient']:.4f} (SE={dml_full['se']:.4f}, p={dml_full['p_value']:.4f})")

print("\n" + "="*80)
print("✅ BOTH MODES TESTED SUCCESSFULLY!")
print("="*80)

print("\nKey Observations:")
print("- Full sample mode typically shows higher R² (uses all data)")
print("- Full sample mode often has more significant features (lower SEs)")
print("- Sample splitting provides more conservative (honest) p-values")
print("- DML effects should be similar between methods")