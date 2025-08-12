#!/usr/bin/env python3
"""
HAAM Analysis with BWS Scores - Complete Colab Script
=====================================================
Analyzes BWS scores (20 interpretable attributes) using HAAM framework
without PCA, maintaining full interpretability.
"""

# Install HAAM package from GitHub
!pip install git+https://github.com/raymondli-me/haam.git

# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

import pandas as pd
import numpy as np
import os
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
    'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 9,
    'figure.dpi': 100
})

print("="*80)
print("HAAM ANALYSIS WITH BWS SCORES")
print("20 Interpretable Attributes from Best-Worst Scaling")
print("="*80)

# ==============================================================================
# CONFIGURATION
# ==============================================================================

# BWS attribute names and metadata
BWS_ATTRIBUTES = {
    1: {'name': 'Work Focus', 'group': 'content', 'short': 'Work', 
        'description': 'Professional career over domestic life'},
    2: {'name': 'Manual Labor', 'group': 'content', 'short': 'Manual',
        'description': 'Physical/industrial over academic work'},
    3: {'name': 'Aspirational', 'group': 'content', 'short': 'Aspire',
        'description': 'Future hopes over current reality'},
    4: {'name': 'Youth-Oriented', 'group': 'content', 'short': 'Youth',
        'description': 'School/education over adult themes'},
    5: {'name': 'Authority Roles', 'group': 'content', 'short': 'Authority',
        'description': 'Uniformed service over civilian life'},
    6: {'name': 'Rural Setting', 'group': 'content', 'short': 'Rural',
        'description': 'Countryside over urban environment'},
    7: {'name': 'Business Owner', 'group': 'content', 'short': 'Business',
        'description': 'Ownership over employee perspective'},
    8: {'name': 'Team Sports', 'group': 'content', 'short': 'Sports',
        'description': 'Organized sports over hobbies'},
    9: {'name': 'Travel/Mobility', 'group': 'content', 'short': 'Travel',
        'description': 'Movement over stable location'},
    10: {'name': 'Romance Focus', 'group': 'content', 'short': 'Romance',
         'description': 'Dating/marriage over friendships'},
    11: {'name': 'Technical/Eng', 'group': 'content', 'short': 'Technical',
         'description': 'Engineering over other work'},
    12: {'name': 'Creative Arts', 'group': 'content', 'short': 'Creative',
         'description': 'Artistic over other activities'},
    13: {'name': 'Life Milestones', 'group': 'content', 'short': 'Milestones',
         'description': 'Major events over daily routines'},
    14: {'name': 'Vocabulary', 'group': 'style', 'short': 'Vocab',
         'description': 'Complex over simple language'},
    15: {'name': 'Sentence Variety', 'group': 'style', 'short': 'Sentences',
         'description': 'Varied over monotonous structure'},
    16: {'name': 'Grammar Quality', 'group': 'style', 'short': 'Grammar',
         'description': 'Polished over error-prone'},
    17: {'name': 'Narrative Flow', 'group': 'style', 'short': 'Flow',
         'description': 'Coherent over disjointed'},
    18: {'name': 'Eloquence', 'group': 'style', 'short': 'Eloquent',
         'description': 'Skillful over awkward expression'},
    19: {'name': 'Emotional Tone', 'group': 'style', 'short': 'Emotional',
         'description': 'Personal over detached tone'},
    20: {'name': 'Writing Clarity', 'group': 'style', 'short': 'Clarity',
         'description': 'Clear over messy presentation'}
}

# ==============================================================================
# LOAD DATA
# ==============================================================================

print("\n1. LOADING BWS DATA...")
print("-"*60)

# Update this path to your Google Drive location
# The file should be in the same folder as your other HAAM analyses
filename = 'bws_final_dataset_with_text.csv'
data_path = f'/content/drive/MyDrive/YOUR_FOLDER_PATH/{filename}'

# Check if file exists, if not try alternate path
if not os.path.exists(data_path):
    # Try alternate path structure
    alt_path = f'/content/drive/MyDrive/bws_final_dataset_with_text.csv'
    if os.path.exists(alt_path):
        data_path = alt_path
    else:
        print(f"ERROR: Data file not found at: {data_path}")
        print("Please update the data_path variable with the correct path to your BWS dataset")
        raise FileNotFoundError(f"Data file not found: {data_path}")

df = pd.read_csv(data_path)
print(f"✓ Loaded: {df.shape[0]} essays, {df.shape[1]} columns")

# Extract BWS features (20 attributes)
bws_cols = [col for col in df.columns if col.startswith('bws_attr_')]
if len(bws_cols) == 0:
    print("ERROR: No BWS columns found. Expected columns starting with 'bws_attr_'")
    print(f"Available columns: {df.columns.tolist()}")
    raise ValueError("BWS columns not found in dataset")

bws_features = df[bws_cols].values
feature_names = [BWS_ATTRIBUTES[i]['name'] for i in range(1, 21)]
feature_names_short = [BWS_ATTRIBUTES[i]['short'] for i in range(1, 21)]

# Extract outcomes
social_class = df['social_class'].values.astype(float)
ai_rating = df['ai_rating'].values.astype(float)
human_rating = df['SC_RATING_11'].values.astype(float)  # or 'human_rating' depending on your column name

# Extract text if available
texts = df['text'].values if 'text' in df.columns else None

print(f"\nData summary:")
print(f"  BWS features shape: {bws_features.shape}")
print(f"  Valid Y (social class): {(~np.isnan(social_class)).sum()}")
print(f"  Valid AI ratings: {(~np.isnan(ai_rating)).sum()}")
print(f"  Valid HU ratings: {(~np.isnan(human_rating)).sum()}")
print(f"  Texts available: {'Yes' if texts is not None else 'No'}")

# Create output directory
output_dir = 'haam_bws_results'
os.makedirs(output_dir, exist_ok=True)

# ==============================================================================
# STANDARDIZE FEATURES
# ==============================================================================

print("\n2. FEATURE PREPROCESSING...")
print("-"*60)

# Check if features are already scaled (0-100) or need standardization
feature_range = (bws_features.min(), bws_features.max())
print(f"  Feature range: [{feature_range[0]:.1f}, {feature_range[1]:.1f}]")

# Standardize BWS features for comparability in regression
scaler = StandardScaler()
bws_features_std = scaler.fit_transform(bws_features)
print(f"✓ Standardized {bws_features.shape[1]} BWS attributes")

# ==============================================================================
# DEBIASED LASSO ANALYSIS (HAAM-STYLE)
# ==============================================================================

print("\n3. RUNNING DEBIASED LASSO ANALYSIS...")
print("-"*60)

def fit_debiased_lasso_with_splitting(X, y, feature_names, outcome_name):
    """
    Fit debiased LASSO with sample splitting for valid inference.
    Follows HAAM methodology but with interpretable features.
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
    
    # Standardize y for regression
    y_scaler = StandardScaler()
    y_std = y_scaler.fit_transform(y_clean.reshape(-1, 1)).ravel()
    
    # Sample splitting for debiased inference
    n_half = n_samples // 2
    np.random.seed(42)
    indices = np.random.permutation(n_samples)
    split1_idx = indices[:n_half]
    split2_idx = indices[n_half:]
    
    # Fit LASSO on first half
    X_split1 = X_clean[split1_idx]
    y_split1 = y_std[split1_idx]
    
    lasso_cv = LassoCV(cv=5, max_iter=10000, random_state=42)
    lasso_cv.fit(X_split1, y_split1)
    
    # Get selected features
    selected = np.where(np.abs(lasso_cv.coef_) > 1e-10)[0]
    n_selected = len(selected)
    
    # Post-LASSO OLS on second half with selected features
    if n_selected > 0:
        X_split2 = X_clean[split2_idx][:, selected]
        y_split2 = y_std[split2_idx]
        
        X_split2_with_const = sm.add_constant(X_split2)
        ols_model = sm.OLS(y_split2, X_split2_with_const).fit()
        
        # Store coefficients
        coefficients = np.zeros(len(feature_names))
        coefficients[selected] = ols_model.params[1:]  # Skip intercept
        std_errors = np.zeros(len(feature_names))
        std_errors[selected] = ols_model.bse[1:]
        
        # Calculate R² on second half
        y_pred = ols_model.predict(X_split2_with_const)
        r2_split2 = 1 - np.sum((y_split2 - y_pred)**2) / np.sum((y_split2 - np.mean(y_split2))**2)
    else:
        coefficients = np.zeros(len(feature_names))
        std_errors = np.zeros(len(feature_names))
        r2_split2 = 0
    
    # Cross-validated R² on full data for comparison
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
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
    
    # Print summary
    print(f"  Variables selected: {n_selected}/{len(feature_names)}")
    print(f"  R² (split 2): {r2_split2:.4f}")
    print(f"  R² (CV full): {r2_cv:.4f}")
    print(f"  Alpha (λ): {lasso_cv.alpha_:.6f}")
    
    if n_selected > 0:
        print(f"\n  Top selected attributes:")
        top_indices = selected[np.argsort(np.abs(coefficients[selected]))[::-1][:5]]
        for idx in top_indices:
            print(f"    {feature_names[idx]:20s}: β = {coefficients[idx]:+.3f} (SE = {std_errors[idx]:.3f})")
    
    return {
        'coefficients': coefficients,
        'std_errors': std_errors,
        'selected': selected,
        'n_selected': n_selected,
        'r2_split2': r2_split2,
        'r2_cv': r2_cv,
        'alpha': lasso_cv.alpha_,
        'n_samples': n_samples
    }

# Fit models for all outcomes
outcomes = {
    'Y': ('Social Class', social_class),
    'AI': ('AI Rating', ai_rating),
    'HU': ('Human Rating', human_rating)
}

results = {}
for outcome_code, (outcome_label, outcome_values) in outcomes.items():
    results[outcome_code] = fit_debiased_lasso_with_splitting(
        bws_features_std, outcome_values, feature_names, outcome_label
    )

# ==============================================================================
# CALCULATE HAAM METRICS
# ==============================================================================

print("\n4. CALCULATING HAAM METRICS...")
print("-"*60)

# Calculate Total Effects (Direct relationships)
print("\n📊 TOTAL EFFECTS (Direct Coefficients):")
total_effects = {}

# Y → AI effect
if results['Y'] and results['AI']:
    # This would require DML estimation, for now showing correlation
    mask = ~np.isnan(social_class) & ~np.isnan(ai_rating)
    if mask.sum() > 50:
        corr_y_ai = np.corrcoef(social_class[mask], ai_rating[mask])[0, 1]
        total_effects['Y_AI'] = corr_y_ai
        print(f"  Y → AI: r = {corr_y_ai:.3f}")

# Y → HU effect
if results['Y'] and results['HU']:
    mask = ~np.isnan(social_class) & ~np.isnan(human_rating)
    if mask.sum() > 50:
        corr_y_hu = np.corrcoef(social_class[mask], human_rating[mask])[0, 1]
        total_effects['Y_HU'] = corr_y_hu
        print(f"  Y → HU: r = {corr_y_hu:.3f}")

# HU → AI effect
if results['HU'] and results['AI']:
    mask = ~np.isnan(human_rating) & ~np.isnan(ai_rating)
    if mask.sum() > 50:
        corr_hu_ai = np.corrcoef(human_rating[mask], ai_rating[mask])[0, 1]
        total_effects['HU_AI'] = corr_hu_ai
        print(f"  HU → AI: r = {corr_hu_ai:.3f}")

# Calculate Residual Correlations
print("\n📊 RESIDUAL CORRELATIONS (after controlling for BWS attributes):")
residuals = {}

for outcome_code, outcome_values in [('Y', social_class), ('AI', ai_rating), ('HU', human_rating)]:
    if results[outcome_code] is not None:
        mask = ~np.isnan(outcome_values)
        X_clean = bws_features_std[mask]
        y_clean = outcome_values[mask]
        y_std = StandardScaler().fit_transform(y_clean.reshape(-1, 1)).ravel()
        
        # Predict using coefficients
        y_pred = X_clean @ results[outcome_code]['coefficients']
        residuals[outcome_code] = y_std - y_pred

residual_corrs = {}
# Calculate pairwise residual correlations
for pair in [('AI', 'HU'), ('Y', 'AI'), ('Y', 'HU')]:
    if pair[0] in residuals and pair[1] in residuals:
        # Need to align samples
        outcome1 = {'Y': social_class, 'AI': ai_rating, 'HU': human_rating}[pair[0]]
        outcome2 = {'Y': social_class, 'AI': ai_rating, 'HU': human_rating}[pair[1]]
        mask_both = ~np.isnan(outcome1) & ~np.isnan(outcome2)
        
        if mask_both.sum() > 10:
            # Get residuals for overlapping samples
            X_both = bws_features_std[mask_both]
            
            # Recalculate residuals for consistent samples
            y1_std = StandardScaler().fit_transform(outcome1[mask_both].reshape(-1, 1)).ravel()
            y2_std = StandardScaler().fit_transform(outcome2[mask_both].reshape(-1, 1)).ravel()
            
            pred1 = X_both @ results[pair[0]]['coefficients']
            pred2 = X_both @ results[pair[1]]['coefficients']
            
            resid1 = y1_std - pred1
            resid2 = y2_std - pred2
            
            corr = np.corrcoef(resid1, resid2)[0, 1]
            residual_corrs[f'{pair[0]}_{pair[1]}'] = corr
            print(f"  C({pair[0]},{pair[1]}) = {corr:.3f}")

# Policy Similarities (prediction correlations)
print("\n📊 POLICY SIMILARITIES (prediction correlations):")
predictions = {}
for outcome_code in ['Y', 'AI', 'HU']:
    if results[outcome_code] is not None:
        predictions[outcome_code] = bws_features_std @ results[outcome_code]['coefficients']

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

# 1. Coefficient Heatmap with Interpretable Labels
fig, ax = plt.subplots(figsize=(12, 10))

# Create coefficient matrix
coef_matrix = np.zeros((20, 3))
for i, outcome_code in enumerate(['Y', 'AI', 'HU']):
    if results[outcome_code] is not None:
        coef_matrix[:, i] = results[outcome_code]['coefficients']

# Create custom colormap
vmax = np.abs(coef_matrix).max()

# Create heatmap
im = ax.imshow(coef_matrix, cmap='RdBu_r', aspect='auto', 
               vmin=-vmax, vmax=vmax)

# Set ticks and labels
ax.set_xticks(np.arange(3))
ax.set_xticklabels(['Social Class (Y)', 'AI Rating', 'Human Rating'])
ax.set_yticks(np.arange(20))
ax.set_yticklabels(feature_names)

# Add values
for i in range(20):
    for j in range(3):
        value = coef_matrix[i, j]
        if results[['Y', 'AI', 'HU'][j]] and i in results[['Y', 'AI', 'HU'][j]]['selected']:
            text_color = 'white' if abs(value) > vmax * 0.6 else 'black'
            weight = 'bold'
        else:
            text_color = 'gray'
            weight = 'normal'
        text = ax.text(j, i, f'{value:.2f}', ha='center', va='center',
                      color=text_color, fontweight=weight, fontsize=9)

# Add colorbar
cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label('Standardized Coefficient', rotation=270, labelpad=20)

# Add group labels
ax.axhline(y=12.5, color='black', linewidth=2)
ax.text(-0.7, 6, 'CONTENT\nATTRIBUTES', rotation=0, va='center', ha='center',
        fontweight='bold', fontsize=10)
ax.text(-0.7, 16, 'STYLE\nATTRIBUTES', rotation=0, va='center', ha='center',
        fontweight='bold', fontsize=10)

# Style
ax.set_title('BWS Attribute Coefficients Across Outcomes\n(Bold = Selected by LASSO)', 
             fontsize=14, fontweight='bold', pad=20)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['bottom'].set_visible(False)
ax.spines['left'].set_visible(False)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'bws_coefficient_heatmap.png'), dpi=300, bbox_inches='tight')
plt.show()

# 2. Top Contributors Bar Plot
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for i, (outcome_code, outcome_label) in enumerate([('Y', 'Social Class'), 
                                                    ('AI', 'AI Rating'), 
                                                    ('HU', 'Human Rating')]):
    ax = axes[i]
    
    if results[outcome_code] is not None:
        coefs = results[outcome_code]['coefficients']
        
        # Get top 5 positive and negative
        sorted_idx = np.argsort(coefs)
        top_neg_idx = sorted_idx[:3] if coefs[sorted_idx[0]] < 0 else []
        top_pos_idx = sorted_idx[-3:][::-1] if coefs[sorted_idx[-1]] > 0 else []
        
        # Combine and plot
        plot_indices = list(top_pos_idx) + list(top_neg_idx)
        plot_coefs = [coefs[idx] for idx in plot_indices]
        plot_names = [feature_names_short[idx] for idx in plot_indices]
        
        # Color by group and selection
        colors = []
        for idx in plot_indices:
            if idx in results[outcome_code]['selected']:
                color = '#2563eb' if BWS_ATTRIBUTES[idx+1]['group'] == 'content' else '#16a34a'
            else:
                color = '#94a3b8'  # Gray for non-selected
            colors.append(color)
        
        bars = ax.barh(range(len(plot_names)), plot_coefs, color=colors)
        ax.set_yticks(range(len(plot_names)))
        ax.set_yticklabels(plot_names)
        ax.set_xlabel('Coefficient')
        ax.set_title(f'{outcome_label}\n(R²_cv = {results[outcome_code]["r2_cv"]:.3f})')
        ax.axvline(x=0, color='black', linewidth=0.5)
        ax.grid(True, alpha=0.3, axis='x')
        
        # Add legend for first plot
        if i == 0:
            from matplotlib.patches import Patch
            legend_elements = [
                Patch(facecolor='#2563eb', label='Content (selected)'),
                Patch(facecolor='#16a34a', label='Style (selected)'),
                Patch(facecolor='#94a3b8', label='Not selected')
            ]
            ax.legend(handles=legend_elements, loc='best', fontsize=8)

plt.suptitle('Top Contributing BWS Attributes by Outcome', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'bws_top_contributors.png'), dpi=300, bbox_inches='tight')
plt.show()

# 3. Comprehensive Dashboard
fig = plt.figure(figsize=(16, 10))
gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

# Model Performance
ax1 = fig.add_subplot(gs[0, 0])
outcomes_list = ['Y', 'AI', 'HU']
labels_list = ['Social\nClass', 'AI\nRating', 'Human\nRating']
r2_cv = [results[o]['r2_cv'] if results[o] else 0 for o in outcomes_list]
r2_split = [results[o]['r2_split2'] if results[o] else 0 for o in outcomes_list]

x = np.arange(len(outcomes_list))
width = 0.35
ax1.bar(x - width/2, r2_cv, width, label='CV (full)', color='#3b82f6')
ax1.bar(x + width/2, r2_split, width, label='Split 2', color='#f59e0b')
ax1.set_ylabel('R²')
ax1.set_title('Model Performance')
ax1.set_xticks(x)
ax1.set_xticklabels(labels_list)
ax1.legend(fontsize=8)
ax1.grid(True, alpha=0.3)
ax1.set_ylim(0, max(max(r2_cv), max(r2_split)) * 1.2 if max(r2_cv) > 0 else 0.5)

# Feature Selection
ax2 = fig.add_subplot(gs[0, 1])
n_selected = [results[o]['n_selected'] if results[o] else 0 for o in outcomes_list]
colors = ['#10b981', '#ef4444', '#8b5cf6']
bars = ax2.bar(range(len(outcomes_list)), n_selected, color=colors)
ax2.set_ylabel('Number of Attributes')
ax2.set_title('Selected BWS Attributes')
ax2.set_xticks(range(len(outcomes_list)))
ax2.set_xticklabels(labels_list)
ax2.axhline(y=20, color='gray', linestyle='--', alpha=0.5, label='Total: 20')
ax2.legend(fontsize=8)
ax2.grid(True, alpha=0.3)

# Add value labels on bars
for bar, val in zip(bars, n_selected):
    if val > 0:
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{val}', ha='center', va='bottom', fontweight='bold')

# Sample Sizes
ax3 = fig.add_subplot(gs[0, 2])
sample_sizes = [results[o]['n_samples'] if results[o] else 0 for o in outcomes_list]
bars = ax3.bar(range(len(outcomes_list)), sample_sizes, color=['#6366f1', '#f97316', '#a855f7'])
ax3.set_ylabel('Number of Essays')
ax3.set_title('Sample Sizes')
ax3.set_xticks(range(len(outcomes_list)))
ax3.set_xticklabels(labels_list)
ax3.grid(True, alpha=0.3)

for bar, val in zip(bars, sample_sizes):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
            f'{val}', ha='center', va='bottom', fontweight='bold')

# Content vs Style Importance
ax4 = fig.add_subplot(gs[1, :])
content_importance = []
style_importance = []

for outcome in ['Y', 'AI', 'HU']:
    if results[outcome] is not None:
        coefs = np.abs(results[outcome]['coefficients'])
        content_importance.append(np.mean(coefs[:13]))
        style_importance.append(np.mean(coefs[13:]))
    else:
        content_importance.append(0)
        style_importance.append(0)

x = np.arange(len(outcomes_list))
width = 0.35
ax4.bar(x - width/2, content_importance, width, label='Content Attributes', color='#2563eb')
ax4.bar(x + width/2, style_importance, width, label='Style Attributes', color='#16a34a')
ax4.set_ylabel('Mean |Coefficient|')
ax4.set_title('Content vs Style Importance by Outcome')
ax4.set_xticks(x)
ax4.set_xticklabels(['Social Class', 'AI Rating', 'Human Rating'])
ax4.legend()
ax4.grid(True, alpha=0.3)

# Residual Correlations
ax5 = fig.add_subplot(gs[2, 0])
if residual_corrs:
    pairs = list(residual_corrs.keys())
    corrs = list(residual_corrs.values())
    colors = ['#9333ea' if 'HU' in p else '#334155' for p in pairs]
    bars = ax5.bar(range(len(pairs)), corrs, color=colors)
    ax5.set_ylabel('Correlation')
    ax5.set_title('Residual Correlations\n(after BWS control)')
    ax5.set_xticks(range(len(pairs)))
    ax5.set_xticklabels([f"C({p.replace('_', ',')})" for p in pairs], rotation=45)
    ax5.axhline(y=0, color='black', linewidth=0.5)
    ax5.set_ylim(-0.8, 0.8)
    ax5.grid(True, alpha=0.3)
else:
    ax5.text(0.5, 0.5, 'Insufficient data', ha='center', va='center', transform=ax5.transAxes)
    ax5.set_title('Residual Correlations')

# Policy Similarities
ax6 = fig.add_subplot(gs[2, 1])
if policy_similarities:
    pairs = list(policy_similarities.keys())
    sims = list(policy_similarities.values())
    bars = ax6.bar(range(len(pairs)), sims, color='#64748b')
    ax6.set_ylabel('Correlation')
    ax6.set_title('Policy Similarities\n(prediction correlations)')
    ax6.set_xticks(range(len(pairs)))
    ax6.set_xticklabels([f"r({p.replace('_', ',')})" for p in pairs], rotation=45)
    ax6.set_ylim(0, 1)
    ax6.grid(True, alpha=0.3)
else:
    ax6.text(0.5, 0.5, 'Insufficient data', ha='center', va='center', transform=ax6.transAxes)
    ax6.set_title('Policy Similarities')

# Summary Text
ax7 = fig.add_subplot(gs[2, 2])
ax7.axis('off')

summary_text = "BWS-HAAM SUMMARY\n" + "="*25 + "\n\n"
summary_text += f"Dataset: {len(social_class)} essays\n"
summary_text += f"Features: 20 BWS attributes\n"
summary_text += f"  • Content: 13 attributes\n"
summary_text += f"  • Style: 7 attributes\n\n"

summary_text += "Performance:\n"
avg_r2 = np.mean([r['r2_cv'] for r in results.values() if r])
summary_text += f"  Avg R²(CV): {avg_r2:.3f}\n"

best_model = max(results.items(), key=lambda x: x[1]['r2_cv'] if x[1] else 0)
summary_text += f"  Best: {best_model[0]} (R²={best_model[1]['r2_cv']:.3f})\n\n"

summary_text += "Key Findings:\n"
# Find most important attribute overall
all_coefs = []
for r in results.values():
    if r:
        all_coefs.extend([(abs(c), i) for i, c in enumerate(r['coefficients'])])
if all_coefs:
    all_coefs.sort(reverse=True)
    top_attr_idx = all_coefs[0][1]
    summary_text += f"  Top attribute:\n  {feature_names[top_attr_idx]}\n"

ax7.text(0.05, 0.95, summary_text, ha='left', va='top', fontsize=9,
        transform=ax7.transAxes, family='monospace',
        bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray", alpha=0.3))

plt.suptitle('BWS-HAAM Analysis Dashboard', fontsize=16, fontweight='bold')
plt.savefig(os.path.join(output_dir, 'bws_analysis_dashboard.png'), dpi=300, bbox_inches='tight')
plt.show()

# ==============================================================================
# SAVE RESULTS
# ==============================================================================

print("\n6. SAVING RESULTS...")
print("-"*60)

# Save coefficients to CSV
coef_data = {
    'Attribute': feature_names,
    'Group': [BWS_ATTRIBUTES[i]['group'] for i in range(1, 21)],
    'Description': [BWS_ATTRIBUTES[i]['description'] for i in range(1, 21)]
}

for outcome in ['Y', 'AI', 'HU']:
    if results[outcome]:
        coef_data[f'{outcome}_coef'] = results[outcome]['coefficients']
        coef_data[f'{outcome}_se'] = results[outcome]['std_errors']
        coef_data[f'{outcome}_selected'] = [1 if i in results[outcome]['selected'] else 0 
                                           for i in range(20)]
    else:
        coef_data[f'{outcome}_coef'] = np.nan
        coef_data[f'{outcome}_se'] = np.nan
        coef_data[f'{outcome}_selected'] = 0

coef_df = pd.DataFrame(coef_data)
coef_path = os.path.join(output_dir, 'bws_coefficients.csv')
coef_df.to_csv(coef_path, index=False)
print(f"✓ Saved coefficients: {coef_path}")

# Save summary statistics
summary = {
    'dataset': 'BWS Scores (20 interpretable attributes)',
    'n_essays': len(social_class),
    'n_attributes': 20,
    'attribute_groups': {
        'content': 13,
        'style': 7
    },
    'model_performance': {},
    'total_effects': total_effects,
    'residual_correlations': residual_corrs,
    'policy_similarities': policy_similarities,
    'timestamp': datetime.now().isoformat()
}

for outcome in ['Y', 'AI', 'HU']:
    if results[outcome]:
        summary['model_performance'][outcome] = {
            'r2_cv': float(results[outcome]['r2_cv']),
            'r2_split2': float(results[outcome]['r2_split2']),
            'n_selected': int(results[outcome]['n_selected']),
            'n_samples': int(results[outcome]['n_samples']),
            'alpha': float(results[outcome]['alpha'])
        }

summary_path = os.path.join(output_dir, 'bws_haam_summary.json')
with open(summary_path, 'w') as f:
    json.dump(summary, f, indent=2, default=str)
print(f"✓ Saved summary: {summary_path}")

# ==============================================================================
# KEY INTERPRETATIONS
# ==============================================================================

print("\n7. KEY INTERPRETATIONS...")
print("-"*60)

print("\n📊 STRONGEST PREDICTORS:")
for outcome_code, outcome_label in [('Y', 'Social Class'), ('AI', 'AI Rating'), ('HU', 'Human Rating')]:
    if results[outcome_code] is not None and results[outcome_code]['n_selected'] > 0:
        print(f"\n{outcome_label} (n={results[outcome_code]['n_samples']}, R²_cv={results[outcome_code]['r2_cv']:.3f}):")
        
        coefs = results[outcome_code]['coefficients']
        selected = results[outcome_code]['selected']
        
        # Get selected coefficients
        selected_coefs = [(abs(coefs[i]), i, coefs[i]) for i in selected]
        selected_coefs.sort(reverse=True)
        
        # Top positive
        positive = [x for x in selected_coefs if x[2] > 0][:3]
        if positive:
            print("  Increases with:")
            for _, idx, coef in positive:
                print(f"    • {feature_names[idx]}: β = {coef:+.3f}")
                print(f"      ({BWS_ATTRIBUTES[idx+1]['description']})")
        
        # Top negative
        negative = [x for x in selected_coefs if x[2] < 0][:3]
        if negative:
            print("  Decreases with:")
            for _, idx, coef in negative:
                print(f"    • {feature_names[idx]}: β = {coef:+.3f}")
                print(f"      ({BWS_ATTRIBUTES[idx+1]['description']})")

# ==============================================================================
# FINAL SUMMARY
# ==============================================================================

print("\n" + "="*80)
print("BWS-HAAM ANALYSIS COMPLETE!")
print("="*80)

print(f"\nAll results saved to: {output_dir}/")
print("\nGenerated files:")
print("  📊 bws_coefficients.csv - Full coefficient matrix with standard errors")
print("  📊 bws_haam_summary.json - Model performance and all metrics")
print("  🎨 bws_coefficient_heatmap.png - Visual coefficient matrix")
print("  📊 bws_top_contributors.png - Top attributes by outcome")
print("  📈 bws_analysis_dashboard.png - Comprehensive dashboard")

print("\n✅ Analysis complete with full interpretability!")
print("📖 Each coefficient directly corresponds to a meaningful attribute")
print("🎯 No PCA required - all 20 features have clear, actionable meaning")
print("💡 Review coefficients to understand what drives each outcome")

# Display final metrics
print("\n📋 FINAL METRICS SUMMARY:")
print("-"*60)

if summary['model_performance']:
    print("\nModel Performance (R² cross-validated):")
    for outcome, perf in summary['model_performance'].items():
        outcome_name = {'Y': 'Social Class', 'AI': 'AI Rating', 'HU': 'Human Rating'}[outcome]
        print(f"  {outcome_name}: R²={perf['r2_cv']:.3f}, Selected={perf['n_selected']}/20")

if total_effects:
    print("\nTotal Effects (correlations):")
    for path, effect in total_effects.items():
        print(f"  {path.replace('_', ' → ')}: r = {effect:.3f}")

if residual_corrs:
    print("\nResidual Correlations (after BWS control):")
    for pair, corr in residual_corrs.items():
        print(f"  C({pair.replace('_', ',')}): {corr:.3f}")

if policy_similarities:
    print("\nPolicy Similarities:")
    for pair, sim in policy_similarities.items():
        print(f"  r({pair.replace('_', ',')}): {sim:.3f}")

print("\n🏁 Ready for interpretation and publication!")