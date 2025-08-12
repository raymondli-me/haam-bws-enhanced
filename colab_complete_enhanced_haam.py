#!/usr/bin/env python3
"""
Enhanced HAAM Analysis with BWS Scores - Complete Colab Script
===============================================================
Analyzes BWS scores using enhanced HAAM with complete statistical inference.
Provides p-values, confidence intervals, DML effects, and PoMA.
"""

# ============================================================================
# SETUP AND INSTALLATION
# ============================================================================

# Install enhanced HAAM package from GitHub
!pip install git+https://github.com/raymondli-me/haam-bws-enhanced.git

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

# Add the enhanced module to path
!git clone https://github.com/raymondli-me/haam-bws-enhanced.git
sys.path.insert(0, 'haam-bws-enhanced/haam_enhanced')
from haam_package_enhanced import HAAMAnalysisEnhanced

# Set plotting style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({'font.size': 10, 'figure.dpi': 100})

print("="*80)
print("ENHANCED HAAM ANALYSIS WITH COMPLETE STATISTICS")
print("Human-AI Accuracy Model with BWS Scores")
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
output_dir = 'enhanced_haam_results'
os.makedirs(output_dir, exist_ok=True)

# ============================================================================
# RUN ENHANCED HAAM ANALYSIS
# ============================================================================

print("\n2. RUNNING ENHANCED HAAM ANALYSIS...")
print("-"*60)

# Initialize enhanced HAAM
haam = HAAMAnalysisEnhanced(
    criterion=social_class,
    ai_judgment=ai_rating,
    human_judgment=human_rating,
    features=bws_features,
    feature_names=feature_names,
    standardize=True,
    random_state=42
)

# Fit all models and calculate statistics
results = haam.fit_all_models()

# ============================================================================
# EXPORT RESULTS
# ============================================================================

print("\n3. EXPORTING COMPREHENSIVE RESULTS...")
print("-"*60)

# Export all statistics to CSV files
output_file = os.path.join(output_dir, 'haam_complete_statistics.csv')
haam.export_to_csv(output_file)

# ============================================================================
# CREATE ENHANCED VISUALIZATIONS
# ============================================================================

print("\n4. CREATING VISUALIZATIONS...")
print("-"*60)

# 1. Coefficient Significance Plot
fig, axes = plt.subplots(1, 3, figsize=(18, 8))

for i, outcome in enumerate(['Y', 'AI', 'HU']):
    ax = axes[i]
    
    if outcome in results['post_lasso']:
        res = results['post_lasso'][outcome]
        
        # Get coefficients and p-values
        coefs = res['coefficients']
        pvals = res['p_values']
        selected = res['selected']
        
        # Sort by absolute coefficient value
        sorted_idx = np.argsort(np.abs(coefs))[::-1][:10]  # Top 10
        
        # Prepare data for plotting
        y_pos = np.arange(len(sorted_idx))
        coef_values = [coefs[idx] for idx in sorted_idx]
        names = [feature_names[idx][:15] for idx in sorted_idx]
        
        # Color based on significance
        colors = []
        for idx in sorted_idx:
            if idx not in selected:
                colors.append('#cccccc')  # Not selected
            elif pvals[idx] < 0.01:
                colors.append('#d73027')  # Highly significant
            elif pvals[idx] < 0.05:
                colors.append('#f46d43')  # Significant
            elif pvals[idx] < 0.10:
                colors.append('#fdae61')  # Marginally significant
            else:
                colors.append('#74add1')  # Not significant
        
        # Plot with error bars
        errors = [res['std_errors'][idx] * 1.96 for idx in sorted_idx]
        bars = ax.barh(y_pos, coef_values, xerr=errors, color=colors, capsize=3)
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names)
        ax.set_xlabel('Coefficient (95% CI)')
        ax.set_title(f'{outcome} Model\n(R²_cv={res["r2_cv"]:.3f}, n={res["n_samples"]})')
        ax.axvline(x=0, color='black', linewidth=0.5)
        ax.grid(True, alpha=0.3, axis='x')
        
        # Add significance stars
        for j, (bar, idx) in enumerate(zip(bars, sorted_idx)):
            if pvals[idx] < 0.001:
                ax.text(bar.get_width() + bar.get_x(), bar.get_y() + bar.get_height()/2,
                       '***', ha='left', va='center', fontweight='bold')
            elif pvals[idx] < 0.01:
                ax.text(bar.get_width() + bar.get_x(), bar.get_y() + bar.get_height()/2,
                       '**', ha='left', va='center', fontweight='bold')
            elif pvals[idx] < 0.05:
                ax.text(bar.get_width() + bar.get_x(), bar.get_y() + bar.get_height()/2,
                       '*', ha='left', va='center', fontweight='bold')

# Add legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#d73027', label='p < 0.01'),
    Patch(facecolor='#f46d43', label='p < 0.05'),
    Patch(facecolor='#fdae61', label='p < 0.10'),
    Patch(facecolor='#74add1', label='Not sig.'),
    Patch(facecolor='#cccccc', label='Not selected')
]
axes[2].legend(handles=legend_elements, loc='lower right', fontsize=8)

plt.suptitle('Post-LASSO Coefficients with Statistical Significance', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'coefficient_significance_plot.png'), dpi=300, bbox_inches='tight')
plt.show()

# 2. DML Effects Plot
if results['dml_coefficients']:
    fig, ax = plt.subplots(figsize=(10, 6))
    
    effects = []
    labels = []
    errors = []
    pvals = []
    
    for effect_name, stats in results['dml_coefficients'].items():
        effects.append(stats['coefficient'])
        errors.append(stats['se'] * 1.96)
        labels.append(effect_name.replace('_', ' → '))
        pvals.append(stats['p_value'])
    
    y_pos = np.arange(len(effects))
    
    # Color by significance
    colors = ['#d73027' if p < 0.05 else '#74add1' for p in pvals]
    
    bars = ax.barh(y_pos, effects, xerr=errors, color=colors, capsize=5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel('DML Coefficient (95% CI)')
    ax.set_title('Double Machine Learning Causal Effects')
    ax.axvline(x=0, color='black', linewidth=0.5)
    ax.grid(True, alpha=0.3)
    
    # Add values and significance
    for i, (bar, effect, pval) in enumerate(zip(bars, effects, pvals)):
        sig_str = '***' if pval < 0.001 else '**' if pval < 0.01 else '*' if pval < 0.05 else ''
        ax.text(0.02, i, f'{effect:.3f} {sig_str}', 
                transform=ax.get_yaxis_transform(), ha='left', va='center',
                fontweight='bold', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'dml_effects_plot.png'), dpi=300, bbox_inches='tight')
    plt.show()

# 3. Mediation (PoMA) Plot
if results['mediation']:
    fig, axes = plt.subplots(1, len(results['mediation']), figsize=(6*len(results['mediation']), 5))
    
    if len(results['mediation']) == 1:
        axes = [axes]
    
    for i, (path, stats) in enumerate(results['mediation'].items()):
        ax = axes[i]
        
        # Create stacked bar for total, direct, indirect
        labels = ['Total', 'Direct', 'Indirect']
        values = [stats['total_effect'], stats['direct_effect'], stats['indirect_effect']]
        colors = ['#2c7fb8', '#41b6c4', '#a1dab4']
        
        bars = ax.bar(labels, values, color=colors)
        ax.set_ylabel('Effect Size')
        ax.set_title(f'{path.replace("_", " → ")} Mediation\nPoMA = {stats["poma"]:.1f}%')
        ax.axhline(y=0, color='black', linewidth=0.5)
        ax.grid(True, alpha=0.3)
        
        # Add values on bars
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, height/2,
                   f'{val:.3f}', ha='center', va='center', fontweight='bold')
    
    plt.suptitle('Mediation Analysis - Proportion of Mediation Accounted For (PoMA)', 
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'mediation_poma_plot.png'), dpi=300, bbox_inches='tight')
    plt.show()

# 4. Comprehensive Summary Table
fig, ax = plt.subplots(figsize=(14, 10))
ax.axis('tight')
ax.axis('off')

# Create summary data
summary_data = []

# Model performance
summary_data.append(['MODEL PERFORMANCE', '', '', '', '', ''])
summary_data.append(['Outcome', 'N', 'Selected', 'R² (CV)', 'F-stat', 'p-value'])

for outcome in ['Y', 'AI', 'HU']:
    if outcome in results['post_lasso']:
        res = results['post_lasso'][outcome]
        summary_data.append([
            outcome,
            str(res['n_samples']),
            f"{res['n_selected']}/20",
            f"{res['r2_cv']:.3f}",
            f"{res['f_stat']:.2f}",
            f"{res['f_pvalue']:.4f}"
        ])

summary_data.append(['', '', '', '', '', ''])
summary_data.append(['DML CAUSAL EFFECTS', '', '', '', '', ''])
summary_data.append(['Path', 'Coefficient', 'SE', 't-stat', 'p-value', '95% CI'])

for effect, stats in results['dml_coefficients'].items():
    summary_data.append([
        effect.replace('_', '→'),
        f"{stats['coefficient']:.4f}",
        f"{stats['se']:.4f}",
        f"{stats['t_stat']:.2f}",
        f"{stats['p_value']:.4f}",
        f"[{stats['ci_lower']:.3f}, {stats['ci_upper']:.3f}]"
    ])

if results['mediation']:
    summary_data.append(['', '', '', '', '', ''])
    summary_data.append(['MEDIATION (PoMA)', '', '', '', '', ''])
    summary_data.append(['Path', 'Total', 'Direct', 'Indirect', 'PoMA%', ''])
    
    for path, stats in results['mediation'].items():
        summary_data.append([
            path.replace('_', '→'),
            f"{stats['total_effect']:.4f}",
            f"{stats['direct_effect']:.4f}",
            f"{stats['indirect_effect']:.4f}",
            f"{stats['poma']:.1f}%",
            ''
        ])

# Create table
table = ax.table(cellText=summary_data, loc='center', cellLoc='left')
table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1, 1.5)

# Style header rows
for i in [0, 1, 7, 8, 13, 14]:  # Adjust based on your data
    if i < len(summary_data):
        for j in range(6):
            table[(i, j)].set_facecolor('#e6f2ff')
            table[(i, j)].set_text_props(weight='bold')

plt.title('HAAM Analysis - Comprehensive Statistical Summary', 
          fontsize=14, fontweight='bold', pad=20)
plt.savefig(os.path.join(output_dir, 'comprehensive_summary_table.png'), 
            dpi=300, bbox_inches='tight')
plt.show()

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "="*80)
print("ENHANCED ANALYSIS COMPLETE!")
print("="*80)

print(f"\nAll results saved to: {output_dir}/")
print("\nGenerated outputs:")
print("  📊 haam_complete_statistics.csv - All coefficients with SE, p-values, CIs")
print("  📊 haam_complete_statistics_dml.csv - DML causal effects")
print("  📊 haam_complete_statistics_mediation.csv - PoMA mediation analysis")
print("  🎨 coefficient_significance_plot.png - Coefficients with significance levels")
print("  📈 dml_effects_plot.png - DML causal effects visualization")
print("  📊 mediation_poma_plot.png - Mediation breakdown")
print("  📋 comprehensive_summary_table.png - Complete statistical summary")

print("\n✅ Complete statistics available:")
print("  • Post-LASSO coefficients with robust standard errors")
print("  • P-values and 95% confidence intervals")
print("  • DML causal effects with inference")
print("  • PoMA (Proportion of Mediation Accounted for)")
print("  • Model diagnostics (R², F-stats, AIC, BIC)")
print("  • Residual correlations and policy similarities")

# Display key findings
print("\n📋 KEY STATISTICAL FINDINGS:")
print("-"*60)

# Significant predictors
for outcome in ['Y', 'AI', 'HU']:
    if outcome in results['post_lasso']:
        res = results['post_lasso'][outcome]
        sig_features = [feature_names[i] for i in range(20) 
                       if res['p_values'][i] < 0.05 and i in res['selected']]
        if sig_features:
            print(f"\n{outcome} - Significant predictors (p<0.05):")
            for feat in sig_features[:5]:  # Top 5
                idx = feature_names.index(feat)
                print(f"  • {feat}: β={res['coefficients'][idx]:.3f} (p={res['p_values'][idx]:.4f})")

# DML effects
if results['dml_coefficients']:
    print("\nCausal Effects (DML):")
    for effect, stats in results['dml_coefficients'].items():
        if stats['p_value'] < 0.05:
            print(f"  • {effect.replace('_', '→')}: {stats['coefficient']:.3f} "
                  f"(p={stats['p_value']:.4f}) ***")

# Mediation
if results['mediation']:
    print("\nMediation (PoMA):")
    for path, stats in results['mediation'].items():
        print(f"  • {path.replace('_', '→')}: {stats['poma']:.1f}% mediated by features")

print("\n🎯 Analysis provides complete statistical inference for publication-ready results!")
print("\n📚 GitHub Repository: https://github.com/raymondli-me/haam-bws-enhanced")