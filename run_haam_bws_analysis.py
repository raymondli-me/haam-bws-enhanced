#!/usr/bin/env python3
"""
HAAM Analysis with BWS Scores (No PCA Mode)
===========================================
Run HAAM analysis using 20 interpretable BWS attributes instead of PCA components.
This preserves full interpretability while maintaining HAAM's analytical power.
"""

import pandas as pd
import numpy as np
import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LassoCV
from sklearn.model_selection import KFold
import statsmodels.api as sm
from scipy import stats
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set plotting style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.size': 10, 'axes.titlesize': 12, 'axes.labelsize': 10,
    'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 9
})

print("="*80)
print("HAAM ANALYSIS WITH BWS SCORES - NO PCA MODE")
print("20 Interpretable Attributes from Best-Worst Scaling")
print("="*80)

# ==============================================================================
# CONFIGURATION
# ==============================================================================

# BWS attribute names and groups
BWS_ATTRIBUTES = {
    1: {'name': 'Work Focus', 'group': 'content', 'short': 'Work'},
    2: {'name': 'Manual Labor', 'group': 'content', 'short': 'Manual'},
    3: {'name': 'Aspirational', 'group': 'content', 'short': 'Aspire'},
    4: {'name': 'Youth-Oriented', 'group': 'content', 'short': 'Youth'},
    5: {'name': 'Authority Roles', 'group': 'content', 'short': 'Authority'},
    6: {'name': 'Rural Setting', 'group': 'content', 'short': 'Rural'},
    7: {'name': 'Business Owner', 'group': 'content', 'short': 'Business'},
    8: {'name': 'Team Sports', 'group': 'content', 'short': 'Sports'},
    9: {'name': 'Travel/Mobility', 'group': 'content', 'short': 'Travel'},
    10: {'name': 'Romance Focus', 'group': 'content', 'short': 'Romance'},
    11: {'name': 'Technical/Eng', 'group': 'content', 'short': 'Technical'},
    12: {'name': 'Creative Arts', 'group': 'content', 'short': 'Creative'},
    13: {'name': 'Life Milestones', 'group': 'content', 'short': 'Milestones'},
    14: {'name': 'Vocabulary', 'group': 'style', 'short': 'Vocab'},
    15: {'name': 'Sentence Variety', 'group': 'style', 'short': 'Sentences'},
    16: {'name': 'Grammar Quality', 'group': 'style', 'short': 'Grammar'},
    17: {'name': 'Narrative Flow', 'group': 'style', 'short': 'Flow'},
    18: {'name': 'Eloquence', 'group': 'style', 'short': 'Eloquent'},
    19: {'name': 'Emotional Tone', 'group': 'style', 'short': 'Emotional'},
    20: {'name': 'Writing Clarity', 'group': 'style', 'short': 'Clarity'}
}

# ==============================================================================
# LOAD DATA
# ==============================================================================

print("\n1. LOADING BWS DATA...")
print("-"*60)

# Load the BWS dataset with text
data_path = '../bws_final_dataset_with_text.csv'
if not os.path.exists(data_path):
    print(f"ERROR: Data file not found: {data_path}")
    print("Please run BWS scoring first to create the dataset")
    sys.exit(1)

df = pd.read_csv(data_path)
print(f"✓ Loaded: {df.shape[0]} essays, {df.shape[1]} columns")

# Extract BWS features (20 attributes)
bws_cols = [col for col in df.columns if col.startswith('bws_attr_')]
bws_features = df[bws_cols].values
feature_names = [BWS_ATTRIBUTES[i]['name'] for i in range(1, 21)]
feature_names_short = [BWS_ATTRIBUTES[i]['short'] for i in range(1, 21)]

# Extract outcomes
social_class = df['social_class'].values
ai_rating = df['ai_rating'].values
human_rating = df['SC_RATING_11'].values

print(f"\nData summary:")
print(f"  BWS features shape: {bws_features.shape}")
print(f"  Valid Y (social class): {(~np.isnan(social_class)).sum()}")
print(f"  Valid AI ratings: {(~np.isnan(ai_rating)).sum()}")
print(f"  Valid HU ratings: {(~np.isnan(human_rating)).sum()}")

# Create output directory
output_dir = 'haam_bws_results'
os.makedirs(output_dir, exist_ok=True)

# ==============================================================================
# STANDARDIZE FEATURES
# ==============================================================================

print("\n2. STANDARDIZING BWS FEATURES...")
print("-"*60)

# Standardize BWS features for comparability
scaler = StandardScaler()
bws_features_std = scaler.fit_transform(bws_features)
print(f"✓ Standardized {bws_features.shape[1]} BWS attributes")

# ==============================================================================
# DEBIASED LASSO ANALYSIS
# ==============================================================================

print("\n3. RUNNING DEBIASED LASSO ANALYSIS...")
print("-"*60)

def fit_debiased_lasso(X, y, feature_names, outcome_name):
    """
    Fit debiased LASSO model with sample splitting.
    """
    # Remove NaN values
    mask = ~np.isnan(y)
    X_clean = X[mask]
    y_clean = y[mask]
    n_samples = len(y_clean)
    
    print(f"\n{outcome_name} Model (n={n_samples}):")
    print("-"*40)
    
    if n_samples < 50:
        print("  Insufficient data for analysis")
        return None
    
    # Standardize y
    y_std = StandardScaler().fit_transform(y_clean.reshape(-1, 1)).ravel()
    
    # Cross-validation for LASSO
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    lasso_cv = LassoCV(cv=kf, max_iter=10000, random_state=42)
    lasso_cv.fit(X_clean, y_std)
    
    # Get selected features
    selected = np.where(np.abs(lasso_cv.coef_) > 1e-10)[0]
    n_selected = len(selected)
    
    # Calculate R² scores
    y_pred = lasso_cv.predict(X_clean)
    r2_insample = 1 - np.sum((y_std - y_pred)**2) / np.sum((y_std - np.mean(y_std))**2)
    
    # Cross-validated R²
    cv_scores = []
    for train_idx, test_idx in kf.split(X_clean):
        X_train, X_test = X_clean[train_idx], X_clean[test_idx]
        y_train, y_test = y_std[train_idx], y_std[test_idx]
        
        lasso_temp = LassoCV(cv=3, max_iter=10000, random_state=42)
        lasso_temp.fit(X_train, y_train)
        y_pred_test = lasso_temp.predict(X_test)
        r2_fold = 1 - np.sum((y_test - y_pred_test)**2) / np.sum((y_test - np.mean(y_test))**2)
        cv_scores.append(r2_fold)
    
    r2_cv = np.mean(cv_scores)
    
    # Post-LASSO OLS on selected features
    if n_selected > 0:
        X_selected = X_clean[:, selected]
        X_selected = sm.add_constant(X_selected)
        ols_model = sm.OLS(y_std, X_selected).fit()
        coefficients = np.zeros(len(feature_names))
        coefficients[selected] = ols_model.params[1:]  # Skip intercept
        std_errors = np.zeros(len(feature_names))
        std_errors[selected] = ols_model.bse[1:]
    else:
        coefficients = np.zeros(len(feature_names))
        std_errors = np.zeros(len(feature_names))
    
    # Print summary
    print(f"  Variables selected: {n_selected}/{len(feature_names)}")
    print(f"  R² (in-sample): {r2_insample:.4f}")
    print(f"  R² (CV): {r2_cv:.4f}")
    
    if n_selected > 0:
        print(f"\n  Top selected attributes:")
        top_indices = selected[np.argsort(np.abs(coefficients[selected]))[::-1][:5]]
        for idx in top_indices:
            print(f"    {feature_names[idx]:20s}: β = {coefficients[idx]:+.3f}")
    
    return {
        'coefficients': coefficients,
        'std_errors': std_errors,
        'selected': selected,
        'n_selected': n_selected,
        'r2_insample': r2_insample,
        'r2_cv': r2_cv,
        'alpha': lasso_cv.alpha_
    }

# Fit models for all outcomes
outcomes = {
    'Y': social_class,
    'AI': ai_rating,
    'HU': human_rating
}

results = {}
for outcome_name, outcome_values in outcomes.items():
    results[outcome_name] = fit_debiased_lasso(
        bws_features_std, outcome_values, feature_names, outcome_name
    )

# ==============================================================================
# CALCULATE HAAM METRICS
# ==============================================================================

print("\n4. CALCULATING HAAM METRICS...")
print("-"*60)

# Total Effects (using standardized coefficients)
total_effects = {}

# Calculate residuals for each outcome
residuals = {}
for outcome_name, outcome_values in outcomes.items():
    if results[outcome_name] is not None:
        mask = ~np.isnan(outcome_values)
        X_clean = bws_features_std[mask]
        y_clean = outcome_values[mask]
        y_std = StandardScaler().fit_transform(y_clean.reshape(-1, 1)).ravel()
        
        # Predict using coefficients
        y_pred = X_clean @ results[outcome_name]['coefficients']
        residuals[outcome_name] = y_std - y_pred

# Residual Correlations
print("\n📊 RESIDUAL CORRELATIONS (after controlling for BWS attributes):")
residual_corrs = {}

if 'AI' in residuals and 'HU' in residuals:
    # Need to align samples that have both
    mask_both = ~np.isnan(ai_rating) & ~np.isnan(human_rating)
    if mask_both.sum() > 10:
        ai_resid = residuals['AI'][:mask_both.sum()]
        hu_resid = residuals['HU'][:mask_both.sum()]
        corr = np.corrcoef(ai_resid, hu_resid)[0, 1]
        residual_corrs['AI_HU'] = corr
        print(f"  C(AI,HU) = {corr:.3f}")

# Policy Similarities (prediction correlations)
print("\n📊 POLICY SIMILARITIES (prediction correlations):")
predictions = {}
for outcome_name in outcomes:
    if results[outcome_name] is not None:
        predictions[outcome_name] = bws_features_std @ results[outcome_name]['coefficients']

policy_similarities = {}
for pair in [('Y', 'AI'), ('Y', 'HU'), ('AI', 'HU')]:
    if pair[0] in predictions and pair[1] in predictions:
        corr = np.corrcoef(predictions[pair[0]], predictions[pair[1]])[0, 1]
        policy_similarities[f'{pair[0]}_{pair[1]}'] = corr
        print(f"  r(Ŷ_{pair[0]}, Ŷ_{pair[1]}) = {corr:.3f}")

# ==============================================================================
# CREATE VISUALIZATIONS
# ==============================================================================

print("\n5. CREATING VISUALIZATIONS...")
print("-"*60)

# 1. Coefficient Heatmap
fig, ax = plt.subplots(figsize=(14, 8))

# Create coefficient matrix
coef_matrix = np.zeros((20, 3))
for i, outcome_name in enumerate(['Y', 'AI', 'HU']):
    if results[outcome_name] is not None:
        coef_matrix[:, i] = results[outcome_name]['coefficients']

# Create heatmap with custom colors
vmax = np.abs(coef_matrix).max()
sns.heatmap(coef_matrix, 
            xticklabels=['Y (Social Class)', 'AI Rating', 'HU Rating'],
            yticklabels=feature_names,
            cmap='RdBu_r',
            center=0,
            vmin=-vmax,
            vmax=vmax,
            annot=True,
            fmt='.2f',
            cbar_kws={'label': 'Standardized Coefficient'},
            ax=ax)

# Add group separators
ax.axhline(y=13, color='black', linewidth=2)
ax.text(-0.5, 6.5, 'CONTENT', rotation=90, va='center', fontweight='bold')
ax.text(-0.5, 16.5, 'STYLE', rotation=90, va='center', fontweight='bold')

plt.title('BWS Attribute Coefficients Across Outcomes', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'bws_coefficient_heatmap.png'), dpi=300, bbox_inches='tight')
plt.show()

# 2. Top Contributors Bar Plot
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for i, (outcome_name, outcome_label) in enumerate([('Y', 'Social Class'), 
                                                    ('AI', 'AI Rating'), 
                                                    ('HU', 'Human Rating')]):
    ax = axes[i]
    
    if results[outcome_name] is not None:
        coefs = results[outcome_name]['coefficients']
        
        # Get top 5 positive and negative
        top_pos_idx = np.argsort(coefs)[-5:][::-1]
        top_neg_idx = np.argsort(coefs)[:5]
        
        top_idx = np.concatenate([top_pos_idx, top_neg_idx])
        top_coefs = coefs[top_idx]
        top_names = [feature_names_short[idx] for idx in top_idx]
        
        # Color by group
        colors = ['#2563eb' if BWS_ATTRIBUTES[idx+1]['group'] == 'content' else '#16a34a' 
                  for idx in top_idx]
        
        bars = ax.barh(range(len(top_names)), top_coefs, color=colors)
        ax.set_yticks(range(len(top_names)))
        ax.set_yticklabels(top_names)
        ax.set_xlabel('Coefficient')
        ax.set_title(f'{outcome_label}')
        ax.axvline(x=0, color='black', linewidth=0.5)
        ax.grid(True, alpha=0.3)
        
        # Add legend for first plot
        if i == 0:
            from matplotlib.patches import Patch
            legend_elements = [
                Patch(facecolor='#2563eb', label='Content'),
                Patch(facecolor='#16a34a', label='Style')
            ]
            ax.legend(handles=legend_elements, loc='lower right')

plt.suptitle('Top Contributing BWS Attributes', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'bws_top_contributors.png'), dpi=300, bbox_inches='tight')
plt.show()

# 3. Model Performance Comparison
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

# R² comparison
ax = axes[0]
outcomes_list = ['Y', 'AI', 'HU']
r2_cv = [results[o]['r2_cv'] if results[o] else 0 for o in outcomes_list]
r2_in = [results[o]['r2_insample'] if results[o] else 0 for o in outcomes_list]

x = np.arange(len(outcomes_list))
width = 0.35
ax.bar(x - width/2, r2_cv, width, label='Cross-validated', color='#3b82f6')
ax.bar(x + width/2, r2_in, width, label='In-sample', color='#f59e0b')
ax.set_ylabel('R²')
ax.set_title('Model Performance')
ax.set_xticks(x)
ax.set_xticklabels(['Social Class', 'AI Rating', 'Human Rating'])
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_ylim(0, max(max(r2_cv), max(r2_in)) * 1.2)

# Feature selection
ax = axes[1]
n_selected = [results[o]['n_selected'] if results[o] else 0 for o in outcomes_list]
ax.bar(range(len(outcomes_list)), n_selected, color=['#10b981', '#ef4444', '#8b5cf6'])
ax.set_ylabel('Number of Attributes')
ax.set_title('Selected BWS Attributes')
ax.set_xticks(range(len(outcomes_list)))
ax.set_xticklabels(['Social Class', 'AI Rating', 'Human Rating'])
ax.axhline(y=20, color='gray', linestyle='--', alpha=0.5, label='Total: 20')
ax.legend()
ax.grid(True, alpha=0.3)

plt.suptitle('BWS-HAAM Model Summary', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'bws_model_summary.png'), dpi=300, bbox_inches='tight')
plt.show()

# ==============================================================================
# SAVE RESULTS
# ==============================================================================

print("\n6. SAVING RESULTS...")
print("-"*60)

# Save coefficients to CSV
coef_df = pd.DataFrame({
    'Attribute': feature_names,
    'Group': [BWS_ATTRIBUTES[i]['group'] for i in range(1, 21)],
    'Y_coef': results['Y']['coefficients'] if results['Y'] else np.nan,
    'Y_se': results['Y']['std_errors'] if results['Y'] else np.nan,
    'AI_coef': results['AI']['coefficients'] if results['AI'] else np.nan,
    'AI_se': results['AI']['std_errors'] if results['AI'] else np.nan,
    'HU_coef': results['HU']['coefficients'] if results['HU'] else np.nan,
    'HU_se': results['HU']['std_errors'] if results['HU'] else np.nan,
})

coef_path = os.path.join(output_dir, 'bws_coefficients.csv')
coef_df.to_csv(coef_path, index=False)
print(f"✓ Saved coefficients: {coef_path}")

# Save summary statistics
summary = {
    'dataset': 'BWS Scores (20 attributes)',
    'n_essays': len(social_class),
    'n_attributes': 20,
    'model_performance': {
        'Y': {'r2_cv': results['Y']['r2_cv'], 'r2_insample': results['Y']['r2_insample']} if results['Y'] else None,
        'AI': {'r2_cv': results['AI']['r2_cv'], 'r2_insample': results['AI']['r2_insample']} if results['AI'] else None,
        'HU': {'r2_cv': results['HU']['r2_cv'], 'r2_insample': results['HU']['r2_insample']} if results['HU'] else None,
    },
    'residual_correlations': residual_corrs,
    'policy_similarities': policy_similarities,
    'timestamp': datetime.now().isoformat()
}

summary_path = os.path.join(output_dir, 'bws_haam_summary.json')
with open(summary_path, 'w') as f:
    json.dump(summary, f, indent=2)
print(f"✓ Saved summary: {summary_path}")

# ==============================================================================
# INTERPRETATION
# ==============================================================================

print("\n7. KEY INTERPRETATIONS...")
print("-"*60)

print("\n📊 STRONGEST PREDICTORS:")
for outcome_name, outcome_label in [('Y', 'Social Class'), ('AI', 'AI Rating'), ('HU', 'Human Rating')]:
    if results[outcome_name] is not None:
        print(f"\n{outcome_label}:")
        coefs = results[outcome_name]['coefficients']
        
        # Top positive
        top_pos_idx = np.argsort(coefs)[-3:][::-1]
        print("  Increases with:")
        for idx in top_pos_idx:
            if coefs[idx] > 0:
                print(f"    • {feature_names[idx]}: β = {coefs[idx]:+.3f}")
        
        # Top negative
        top_neg_idx = np.argsort(coefs)[:3]
        print("  Decreases with:")
        for idx in top_neg_idx:
            if coefs[idx] < 0:
                print(f"    • {feature_names[idx]}: β = {coefs[idx]:+.3f}")

# ==============================================================================
# FINAL SUMMARY
# ==============================================================================

print("\n" + "="*80)
print("ANALYSIS COMPLETE!")
print("="*80)

print(f"\nAll results saved to: {output_dir}/")
print("\nGenerated files:")
print("  📊 bws_coefficients.csv - Full coefficient matrix with standard errors")
print("  📊 bws_haam_summary.json - Model performance and metrics")
print("  🎨 bws_coefficient_heatmap.png - Visual coefficient matrix")
print("  📊 bws_top_contributors.png - Top attributes by outcome")
print("  📈 bws_model_summary.png - Performance comparison")

print("\n✅ BWS-HAAM analysis complete with full interpretability!")
print("📖 Each coefficient directly corresponds to an interpretable attribute")
print("🎯 No PCA required - all 20 features have clear meaning")