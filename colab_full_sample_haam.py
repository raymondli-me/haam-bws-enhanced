#!/usr/bin/env python3
"""
Enhanced HAAM Analysis with FULL SAMPLE Post-LASSO
===================================================
Uses sample_split_post_lasso=False for maximum statistical power.
All data is used for both feature selection and coefficient estimation.
"""

# ============================================================================
# SETUP AND INSTALLATION
# ============================================================================

# Install enhanced HAAM package from GitHub (with updated flag support)
!pip install --upgrade git+https://github.com/raymondli-me/haam-bws-enhanced.git

# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

import pandas as pd
import numpy as np
import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Clone and add enhanced module to path
!git clone https://github.com/raymondli-me/haam-bws-enhanced.git
sys.path.insert(0, 'haam-bws-enhanced/haam_enhanced')
from haam_package_enhanced import HAAMAnalysisEnhanced

# Set plotting style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({'font.size': 10, 'figure.dpi': 100})

print("="*80)
print("ENHANCED HAAM ANALYSIS - FULL SAMPLE MODE")
print("Using sample_split_post_lasso=FALSE for maximum power")
print("="*80)

# ============================================================================
# CONFIGURATION
# ============================================================================

# Define BWS attributes
feature_names = [
    'Work Focus', 'Manual Labor', 'Aspirational', 'Youth-Oriented',
    'Authority Roles', 'Rural Setting', 'Business Owner', 'Team Sports',
    'Travel/Mobility', 'Romance Focus', 'Technical/Eng', 'Creative Arts',
    'Life Milestones', 'Vocabulary', 'Sentence Variety', 'Grammar Quality',
    'Narrative Flow', 'Eloquence', 'Emotional Tone', 'Writing Clarity'
]

print("\n⚙️ CONFIGURATION:")
print("-"*60)
print("  Method: Full-sample post-LASSO OLS")
print("  sample_split_post_lasso = FALSE")
print("  Benefits: Uses all data for coefficient estimation")
print("  Trade-off: P-values may have selection bias")
print()

# ============================================================================
# LOAD DATA
# ============================================================================

print("\n1. LOADING DATA...")
print("-"*60)

# Update this path to your Google Drive location
filename = 'bws_final_dataset_with_text.csv'
data_path = f'/content/drive/MyDrive/{filename}'

# Check if file exists, if not try alternate paths
if not os.path.exists(data_path):
    alt_paths = [
        f'/content/drive/MyDrive/2025_06_30_anonymized_data_dmllme_2025_06_30/{filename}',
        f'/content/drive/My Drive/{filename}',
        f'/content/drive/My Drive/2025_06_30_anonymized_data_dmllme_2025_06_30/{filename}'
    ]
    for alt_path in alt_paths:
        if os.path.exists(alt_path):
            data_path = alt_path
            break
    else:
        print(f"ERROR: Data file not found. Please update data_path.")
        print("Tried paths:", [data_path] + alt_paths)
        raise FileNotFoundError(f"Data file not found: {filename}")

df = pd.read_csv(data_path)
print(f"✓ Loaded: {df.shape[0]} essays, {df.shape[1]} columns")

# Extract BWS features
bws_cols = [col for col in df.columns if col.startswith('bws_attr_')]
bws_features = df[bws_cols].values

# Extract outcomes
social_class = df['social_class'].values
ai_rating = df['ai_rating'].values
human_rating = df['SC_RATING_11'].values

print(f"\nData summary:")
print(f"  BWS features: {bws_features.shape}")
print(f"  Valid Y: {(~np.isnan(social_class)).sum()}")
print(f"  Valid AI: {(~np.isnan(ai_rating)).sum()}")
print(f"  Valid HU: {(~np.isnan(human_rating)).sum()}")

# Create output directory
output_dir = 'full_sample_haam_results'
os.makedirs(output_dir, exist_ok=True)

# ============================================================================
# RUN ENHANCED HAAM WITH FULL SAMPLE
# ============================================================================

print("\n2. RUNNING ENHANCED HAAM (FULL SAMPLE MODE)...")
print("-"*60)
print("📌 Using sample_split_post_lasso=False")
print("   → LASSO selects features on full sample")
print("   → OLS estimates coefficients on full sample")
print("   → Maximum statistical power")
print()

# Initialize enhanced HAAM WITHOUT sample splitting
haam = HAAMAnalysisEnhanced(
    criterion=social_class,
    ai_judgment=ai_rating,
    human_judgment=human_rating,
    features=bws_features,
    feature_names=feature_names,
    standardize=True,
    sample_split_post_lasso=False,  # KEY CHANGE: Use full sample
    random_state=42
)

# Fit all models and calculate statistics
results = haam.fit_all_models()

# ============================================================================
# COMPARE WITH SAMPLE SPLITTING (OPTIONAL)
# ============================================================================

print("\n3. COMPARISON WITH SAMPLE SPLITTING...")
print("-"*60)

# Also run with sample splitting for comparison
haam_split = HAAMAnalysisEnhanced(
    criterion=social_class,
    ai_judgment=ai_rating,
    human_judgment=human_rating,
    features=bws_features,
    feature_names=feature_names,
    standardize=True,
    sample_split_post_lasso=True,  # Default: sample splitting
    random_state=42
)

results_split = haam_split.fit_all_models()

# ============================================================================
# COMPARISON VISUALIZATION
# ============================================================================

print("\n4. CREATING COMPARISON VISUALIZATIONS...")
print("-"*60)

# Compare coefficient estimates between methods
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

outcomes = ['Y', 'AI', 'HU']
outcome_labels = ['Social Class', 'AI Rating', 'Human Rating']

for i, (outcome, label) in enumerate(zip(outcomes, outcome_labels)):
    ax = axes[i]
    
    if outcome in results['post_lasso'] and outcome in results_split['post_lasso']:
        # Get coefficients from both methods
        coef_full = results['post_lasso'][outcome]['coefficients']
        coef_split = results_split['post_lasso'][outcome]['coefficients']
        
        # Get selected features from full sample
        selected_full = results['post_lasso'][outcome]['selected']
        
        if len(selected_full) > 0:
            # Plot only selected features
            y_pos = np.arange(len(selected_full))
            
            # Get coefficient values for selected features
            full_values = [coef_full[idx] for idx in selected_full]
            split_values = [coef_split[idx] for idx in selected_full]
            names = [feature_names[idx][:15] for idx in selected_full]
            
            # Create grouped bar plot
            width = 0.35
            bars1 = ax.barh(y_pos - width/2, full_values, width, 
                           label='Full Sample', color='#2563eb', alpha=0.8)
            bars2 = ax.barh(y_pos + width/2, split_values, width,
                           label='Sample Split', color='#dc2626', alpha=0.8)
            
            ax.set_yticks(y_pos)
            ax.set_yticklabels(names)
            ax.set_xlabel('Coefficient Value')
            ax.set_title(f'{label}\n(Full R²={results["post_lasso"][outcome]["r2"]:.3f}, '
                        f'Split R²={results_split["post_lasso"][outcome]["r2"]:.3f})')
            ax.axvline(x=0, color='black', linewidth=0.5)
            ax.legend(loc='best', fontsize=8)
            ax.grid(True, alpha=0.3, axis='x')

plt.suptitle('Full Sample vs Sample Split: Coefficient Comparison', 
            fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'full_vs_split_comparison.png'), 
           dpi=300, bbox_inches='tight')
plt.show()

# ============================================================================
# STATISTICAL POWER COMPARISON
# ============================================================================

print("\n5. STATISTICAL POWER ANALYSIS...")
print("-"*60)

# Create comparison table
comparison_data = []

for outcome in ['Y', 'AI', 'HU']:
    if outcome in results['post_lasso'] and outcome in results_split['post_lasso']:
        res_full = results['post_lasso'][outcome]
        res_split = results_split['post_lasso'][outcome]
        
        # Count significant features at p<0.05
        sig_full = np.sum(res_full['p_values'] < 0.05)
        sig_split = np.sum(res_split['p_values'] < 0.05)
        
        # Average standard errors for selected features
        selected = res_full['selected']
        if len(selected) > 0:
            avg_se_full = np.mean(res_full['std_errors'][selected])
            avg_se_split = np.mean(res_split['std_errors'][selected]) if len(selected) > 0 else 0
        else:
            avg_se_full = avg_se_split = 0
        
        comparison_data.append({
            'Outcome': outcome,
            'N_Selected_Full': res_full['n_selected'],
            'N_Selected_Split': res_split['n_selected'],
            'Sig_Full': sig_full,
            'Sig_Split': sig_split,
            'R2_Full': res_full['r2'],
            'R2_Split': res_split['r2'],
            'R2_CV_Full': res_full['r2_cv'],
            'R2_CV_Split': res_split['r2_cv'],
            'Avg_SE_Full': avg_se_full,
            'Avg_SE_Split': avg_se_split
        })

comp_df = pd.DataFrame(comparison_data)
print("\n📊 METHOD COMPARISON:")
print(comp_df.to_string(index=False))

# Save comparison
comp_df.to_csv(os.path.join(output_dir, 'method_comparison.csv'), index=False)

# ============================================================================
# EXPORT FULL SAMPLE RESULTS
# ============================================================================

print("\n6. EXPORTING FULL SAMPLE RESULTS...")
print("-"*60)

# Export all statistics to CSV files
output_file = os.path.join(output_dir, 'full_sample_statistics.csv')
haam.export_to_csv(output_file)

# ============================================================================
# KEY FINDINGS WITH FULL SAMPLE
# ============================================================================

print("\n" + "="*80)
print("FULL SAMPLE ANALYSIS COMPLETE!")
print("="*80)

print(f"\nAll results saved to: {output_dir}/")
print("\nGenerated outputs:")
print("  📊 full_sample_statistics.csv - Coefficients with full-sample inference")
print("  📊 full_sample_statistics_dml.csv - DML causal effects")
print("  📊 full_sample_statistics_mediation.csv - PoMA mediation analysis")
print("  📈 full_vs_split_comparison.png - Visual comparison of methods")
print("  📊 method_comparison.csv - Statistical comparison table")

print("\n🔍 KEY INSIGHTS FROM FULL SAMPLE ANALYSIS:")
print("-"*60)

# Report power gains
print("\n📈 STATISTICAL POWER GAINS:")
for _, row in comp_df.iterrows():
    outcome_name = {'Y': 'Social Class', 'AI': 'AI Rating', 'HU': 'Human Rating'}[row['Outcome']]
    
    # Calculate relative improvements
    r2_gain = ((row['R2_Full'] - row['R2_Split']) / row['R2_Split'] * 100) if row['R2_Split'] > 0 else 0
    sig_gain = row['Sig_Full'] - row['Sig_Split']
    
    print(f"\n{outcome_name}:")
    print(f"  • R² improvement: {r2_gain:+.1f}%")
    print(f"  • Additional significant features: {sig_gain:+d}")
    print(f"  • Selected features: {row['N_Selected_Full']} (full) vs {row['N_Selected_Split']} (split)")

# Display top predictors with full sample
print("\n📋 STRONGEST PREDICTORS (Full Sample):")
print("-"*60)

for outcome in ['Y', 'AI', 'HU']:
    if outcome in results['post_lasso']:
        res = results['post_lasso'][outcome]
        outcome_name = {'Y': 'Social Class', 'AI': 'AI Rating', 'HU': 'Human Rating'}[outcome]
        
        # Get significant features
        sig_features = [(i, res['coefficients'][i], res['p_values'][i]) 
                       for i in res['selected'] if res['p_values'][i] < 0.05]
        
        if sig_features:
            sig_features.sort(key=lambda x: abs(x[1]), reverse=True)
            print(f"\n{outcome_name} (p<0.05):")
            for idx, coef, pval in sig_features[:5]:
                stars = '***' if pval < 0.001 else '**' if pval < 0.01 else '*'
                print(f"  • {feature_names[idx]}: β={coef:.3f} (p={pval:.4f}) {stars}")

# DML effects with full sample
if results['dml_coefficients']:
    print("\n🎯 CAUSAL EFFECTS (DML with Full Sample):")
    for effect, stats in results['dml_coefficients'].items():
        if stats['p_value'] < 0.05:
            print(f"  • {effect.replace('_', '→')}: {stats['coefficient']:.3f} "
                  f"(SE={stats['se']:.3f}, p={stats['p_value']:.4f})")

print("\n" + "="*80)
print("SUMMARY")
print("="*80)
print("\n✅ Full sample analysis provides:")
print("  • Higher statistical power")
print("  • More precise coefficient estimates")
print("  • Better detection of weak signals")
print("\n⚠️ Trade-offs:")
print("  • P-values may have selection bias")
print("  • Standard errors potentially underestimated")
print("  • Use with caution for strict hypothesis testing")
print("\n💡 Recommendation:")
print("  • Use full sample for exploratory analysis")
print("  • Use sample splitting for confirmatory testing")

print("\n📚 GitHub Repository: https://github.com/raymondli-me/haam-bws-enhanced")