# Enhanced HAAM with BWS Scores - Complete Statistical Inference

## Overview

This is an enhanced version of HAAM (Human-AI Accuracy Model) that works directly with Best-Worst Scaling (BWS) scores, providing complete statistical inference including standard errors, p-values, confidence intervals, DML coefficients, and PoMA (Proportion of Mediation Accounted for).

## Why This Enhancement?

### The Problem
- Original HAAM uses PCA components, which are difficult to interpret
- Standard HAAM output lacks complete statistical inference (no p-values, CIs, etc.)
- Need for publication-ready statistics with proper uncertainty quantification

### The Solution
This enhanced version provides:
1. **Direct BWS Integration**: Works with 20 interpretable BWS attributes instead of PCA components
2. **Complete Statistics**: Full post-LASSO inference with robust standard errors
3. **DML Causal Effects**: Proper causal inference using Double Machine Learning
4. **Mediation Analysis**: PoMA calculations to understand feature mediation
5. **Publication-Ready Output**: All statistics exported to CSV with proper formatting

## How It Works

### 1. Post-LASSO Inference Options
The enhanced HAAM provides two approaches for post-LASSO inference, controlled by the `sample_split_post_lasso` parameter:

#### Option A: Sample Splitting (Default, `sample_split_post_lasso=True`)
Debiased LASSO with two-stage sample splitting for valid inference:

```
Stage 1: Feature Selection (First Half of Data)
- Run LASSO with cross-validation to select relevant features
- Identifies which BWS attributes predict each outcome

Stage 2: Inference (Second Half of Data)  
- Run OLS only on selected features
- Calculate robust standard errors (HC3)
- Generate valid p-values and confidence intervals
```

Benefits:
- Valid statistical inference (no overfitting bias)
- Honest p-values and confidence intervals
- Protection against post-selection inference problems

#### Option B: Full Sample (`sample_split_post_lasso=False`)
Traditional post-LASSO OLS using the full sample:

```
Stage 1: Feature Selection (Full Sample)
- Run LASSO with cross-validation to select relevant features

Stage 2: Inference (Full Sample)
- Run OLS on selected features using same data
- Calculate robust standard errors (HC3)
- Generate p-values and confidence intervals
```

Benefits:
- Uses all data for coefficient estimation
- Higher statistical power
- Better for smaller samples

Trade-offs:
- Potential selection bias in p-values
- May underestimate standard errors
- Less conservative inference

### 2. Double Machine Learning (DML)
For causal effects (Y→AI, Y→HU, HU→AI), we use DML with cross-fitting:

```
For each fold k = 1,...,5:
  1. Split data into training and test
  2. On training: Learn functions to predict T and Y from features
  3. On test: Calculate residuals T̂ and Ŷ
  4. Regress Ŷ on T̂ to get causal effect θ_k
  
Final DML estimate: θ = mean(θ_1,...,θ_5)
```

Key insight: DML removes confounding from BWS features while preserving causal signal.

### 3. Mediation Analysis (PoMA)
Calculates how much of the total effect is mediated through BWS features:

```
Total Effect = Direct Effect + Indirect Effect
PoMA = (Indirect Effect / Total Effect) × 100%
```

Example: If PoMA for Y→AI is 60%, then 60% of social class's effect on AI ratings is explained by the BWS features.

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/haam_enhanced.git

# Install requirements
pip install numpy pandas scikit-learn statsmodels scipy matplotlib seaborn
```

## Usage

### Basic Usage

```python
from haam_enhanced.haam_package_enhanced import HAAMAnalysisEnhanced

# Load your data
import pandas as pd
df = pd.read_csv('bws_final_dataset_with_text.csv')

# Extract BWS features and outcomes
bws_features = df[[f'bws_attr_{i}' for i in range(1, 21)]].values
social_class = df['social_class'].values
ai_rating = df['ai_rating'].values
human_rating = df['SC_RATING_11'].values

# Initialize enhanced HAAM with sample splitting (default)
haam = HAAMAnalysisEnhanced(
    criterion=social_class,
    ai_judgment=ai_rating,
    human_judgment=human_rating,
    features=bws_features,
    feature_names=[...],  # Your feature names
    standardize=True,
    sample_split_post_lasso=True,  # Default: use sample splitting
    random_state=42
)

# Or without sample splitting (full sample OLS)
haam_full = HAAMAnalysisEnhanced(
    criterion=social_class,
    ai_judgment=ai_rating,
    human_judgment=human_rating,
    features=bws_features,
    feature_names=[...],
    standardize=True,
    sample_split_post_lasso=False,  # Use full sample for OLS
    random_state=42
)

# Run complete analysis
results = haam.fit_all_models()

# Export results to CSV
haam.export_to_csv('haam_complete_statistics.csv')
```

### Output Files

The analysis generates three CSV files:

1. **haam_complete_statistics.csv**: Main results
   - Coefficient estimates
   - Standard errors
   - t-statistics
   - p-values
   - 95% confidence intervals
   - Selection indicators

2. **haam_complete_statistics_dml.csv**: DML causal effects
   - Y→AI effect
   - Y→HU effect  
   - HU→AI effect
   - With full inference

3. **haam_complete_statistics_mediation.csv**: Mediation analysis
   - Total effects
   - Direct effects
   - Indirect effects
   - PoMA percentages

## BWS Attributes

The 20 BWS attributes are divided into two groups:

### Content Attributes (1-13)
1. **Work Focus**: Professional career over domestic life
2. **Manual Labor**: Physical/industrial over academic work
3. **Aspirational**: Future hopes over current reality
4. **Youth-Oriented**: School/education over adult themes
5. **Authority Roles**: Uniformed service over civilian life
6. **Rural Setting**: Countryside over urban environment
7. **Business Owner**: Ownership over employee perspective
8. **Team Sports**: Organized sports over hobbies
9. **Travel/Mobility**: Movement over stable location
10. **Romance Focus**: Dating/marriage over friendships
11. **Technical/Eng**: Engineering over other work
12. **Creative Arts**: Artistic over other activities
13. **Life Milestones**: Major events over daily routines

### Style Attributes (14-20)
14. **Vocabulary**: Complex over simple language
15. **Sentence Variety**: Varied over monotonous structure
16. **Grammar Quality**: Polished over error-prone
17. **Narrative Flow**: Coherent over disjointed
18. **Eloquence**: Skillful over awkward expression
19. **Emotional Tone**: Personal over detached tone
20. **Writing Clarity**: Clear over messy presentation

## Statistical Methods

### Post-LASSO Inference
- **With sample splitting (default)**: Valid debiased inference with honest p-values
- **Without sample splitting**: Full-sample OLS with potentially biased but more powerful inference
- Robust standard errors (HC3) for heteroskedasticity
- Cross-validated R² for honest performance assessment

### Model Diagnostics
- R² (in-sample, adjusted, cross-validated)
- F-statistics with p-values
- AIC/BIC for model comparison
- Number of features selected

### Causal Inference
- Double Machine Learning with 5-fold cross-fitting
- Sandwich estimator for robust standard errors
- Partial out confounders using selected features only

## Interpretation Guide

### Coefficient Interpretation
- **Positive coefficient**: Higher BWS attribute → Higher outcome
- **Negative coefficient**: Higher BWS attribute → Lower outcome
- **Magnitude**: Standardized effect size (in SD units)

### P-value Thresholds
- p < 0.001: Strong evidence (***)
- p < 0.01: Moderate evidence (**)
- p < 0.05: Weak evidence (*)
- p ≥ 0.05: Insufficient evidence

### PoMA Interpretation
- 0-30%: Weak mediation
- 30-60%: Moderate mediation
- 60-100%: Strong mediation

## Example Results Interpretation

```
Y Model (Social Class):
  Selected: 12/20 features
  R²_cv = 0.243
  
  Significant predictors (p<0.05):
  • Vocabulary: β=+0.312 (p=0.001) ***
  • Manual Labor: β=-0.187 (p=0.023) *
  
DML Causal Effects:
  Y → AI: 0.452 (p=0.001) ***
  Y → HU: 0.523 (p=0.001) ***
  
Mediation (PoMA):
  Y → AI: 61.2% mediated by features
```

This tells us:
- Social class strongly predicted by vocabulary (+) and manual labor (-)
- Strong causal effects from social class to both AI and human ratings
- Majority (61%) of Y→AI effect explained by BWS features

## Citation

If you use this enhanced HAAM package, please cite:

```bibtex
@software{haam_enhanced_2025,
  title={Enhanced HAAM with Complete Statistical Inference},
  author={Your Name},
  year={2025},
  url={https://github.com/yourusername/haam_enhanced}
}
```

## License

MIT License - See LICENSE file for details

## Contact

For questions or issues, please open a GitHub issue or contact [your email]