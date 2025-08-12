# HAAM-BWS Integration Plan

## Executive Summary
Modify HAAM to accept BWS scores directly (20 interpretable features) instead of embeddings requiring PCA reduction. This preserves interpretability while maintaining HAAM's analytical power.

---

## 1. Current HAAM Architecture

### Current Pipeline:
1. **Input**: Embeddings (e.g., 4096 dimensions from NV-Embed)
2. **PCA Reduction**: 4096 → 200 principal components
3. **Standardization**: Standardize PCA features
4. **Debiased LASSO**: Select relevant PCs for each outcome
5. **Analysis**: Total effects, residual correlations, policy similarities
6. **Visualization**: PC-based visualizations with topic analysis

### Key Components:
- `HAAMAnalysis`: Core analysis class
- `_perform_pca()`: PCA transformation (lines 153-173)
- `fit_debiased_lasso()`: Main analysis method
- Topic analysis: Based on PC loadings
- Visualizations: PC coefficient grids

---

## 2. Proposed BWS Mode Architecture

### New Pipeline:
1. **Input**: BWS scores (20 pre-computed features, 0-100 scale)
2. **Optional Standardization**: Standardize BWS features if requested
3. **No PCA**: Skip PCA entirely, use BWS scores directly
4. **Debiased LASSO**: Select relevant BWS attributes
5. **Analysis**: Same metrics but with interpretable features
6. **Visualization**: Direct attribute coefficient grids

### Key Changes:
```python
# New parameter in __init__
use_pca: bool = True  # Set to False for BWS mode

# New parameter
feature_names: Optional[List[str]] = None  # BWS attribute names
```

---

## 3. Implementation Strategy

### 3.1 Modify HAAMAnalysis Class

#### Constructor Changes:
```python
def __init__(self, 
             criterion: np.ndarray,
             ai_judgment: np.ndarray, 
             human_judgment: np.ndarray,
             embeddings: Optional[np.ndarray] = None,
             features: Optional[np.ndarray] = None,  # NEW: Direct features
             feature_names: Optional[List[str]] = None,  # NEW: Feature names
             texts: Optional[List[str]] = None,
             n_components: int = 200,
             use_pca: bool = True,  # NEW: Toggle PCA
             random_state: int = 42,
             standardize: bool = True):  # Default True for BWS
```

#### Logic Flow:
```python
if use_pca:
    # Original path: embeddings → PCA
    if embeddings is None:
        embeddings = generate_embeddings(texts)
    self._perform_pca()
    self.features = self.results['pca_features']
    self.feature_names = [f'PC{i+1}' for i in range(n_components)]
else:
    # BWS path: use features directly
    if features is None:
        raise ValueError("features must be provided when use_pca=False")
    
    # Optionally standardize BWS features
    if standardize:
        self.features = StandardScaler().fit_transform(features)
    else:
        self.features = features
    
    # Use provided names or defaults
    if feature_names:
        self.feature_names = feature_names
    else:
        self.feature_names = [f'Feature_{i+1}' for i in range(features.shape[1])]
```

### 3.2 Modify Debiased LASSO

Current uses `self.results['pca_features']`, change to:
```python
X = self.features  # Works for both PCA and BWS
```

### 3.3 Modify Visualizations

#### For BWS Mode:
- Replace "PC1, PC2..." labels with actual attribute names
- Color coding: Content attributes (blue), Style attributes (green)
- Sort by coefficient magnitude or thematic grouping
- Add attribute descriptions as tooltips

#### Example Grid Layout:
```
        Y→AI    Y→HU    HU→AI
Work Focus    +0.15   +0.08   +0.12
Manual Labor  -0.35   -0.28   -0.22
Aspirational  +0.21   +0.18   +0.15
...
Vocabulary    +0.18   +0.25   +0.20
Grammar       -0.12   -0.20   -0.15
```

### 3.4 Topic Analysis Modifications

For BWS mode, skip topic extraction since features are already interpretable:
```python
if self.use_pca:
    # Original: Extract topics from PC loadings
    self.topic_analyzer = TopicAnalyzer(...)
else:
    # BWS: Use feature names directly as "topics"
    self.topic_summaries = {
        i: {'name': name, 'description': self.get_bws_description(name)}
        for i, name in enumerate(self.feature_names)
    }
```

---

## 4. BWS-Specific Enhancements

### 4.1 Attribute Grouping
```python
ATTRIBUTE_GROUPS = {
    'content': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],  # Indices 0-12
    'style': [13, 14, 15, 16, 17, 18, 19]  # Indices 13-19
}
```

### 4.2 Enhanced Interpretability
```python
def create_bws_interpretation(self, results):
    """Create human-readable interpretation of BWS results."""
    interpretations = {}
    
    for outcome in ['Y', 'AI', 'HU']:
        top_positive = self.get_top_coefficients(outcome, n=3, positive=True)
        top_negative = self.get_top_coefficients(outcome, n=3, positive=False)
        
        interpretations[outcome] = {
            'increases_with': top_positive,
            'decreases_with': top_negative
        }
    
    return interpretations
```

### 4.3 BWS-Specific Visualizations
1. **Grouped Bar Chart**: Content vs Style contributions
2. **Heatmap**: 20×3 matrix of standardized coefficients
3. **Network Graph**: Relationships between attributes
4. **Importance Plot**: Variable importance across outcomes

---

## 5. Usage Example

```python
# Load BWS data
bws_df = pd.read_csv('bws_final_dataset_with_text.csv')

# Extract BWS scores (20 features)
bws_features = bws_df[[f'bws_attr_{i:02d}_*' for i in range(1, 21)]].values

# Feature names
feature_names = [
    'Work Focus', 'Manual Labor', 'Aspirational', 'Youth-Oriented',
    'Authority Roles', 'Rural Setting', 'Business Owner', 'Team Sports',
    'Travel/Mobility', 'Romance Focus', 'Technical/Engineering', 
    'Creative/Arts', 'Life Milestones', 'Vocabulary Complexity',
    'Sentence Variety', 'Grammar Quality', 'Narrative Flow',
    'Eloquence', 'Emotional Tone', 'Writing Clarity'
]

# Run HAAM without PCA
haam = HAAM(
    criterion=bws_df['social_class'].values,
    ai_judgment=bws_df['ai_rating'].values,
    human_judgment=bws_df['SC_RATING_11'].values,
    features=bws_features,  # Direct BWS features
    feature_names=feature_names,
    texts=bws_df['text'].values,  # Still useful for examples
    use_pca=False,  # KEY: Skip PCA
    standardize=True,  # Standardize BWS scores
    auto_run=True
)

# Results will show interpretable attributes instead of PCs
results = haam.results
```

---

## 6. Benefits of BWS Mode

### Advantages:
1. **Full Interpretability**: Every feature has clear meaning
2. **Theory-Driven**: Features derived from PCA insights
3. **Direct Actionability**: Know exactly what drives outcomes
4. **Simpler Visualizations**: No need for topic extraction
5. **Validation**: Can verify coefficient signs match expectations

### Maintained Capabilities:
- All HAAM metrics (total effects, residual correlations, policy similarities)
- Debiased LASSO for feature selection
- Sample splitting for valid inference
- Cross-validation for performance assessment
- Beautiful visualizations

---

## 7. Implementation Steps

### Phase 1: Core Modifications (Day 1)
1. Add `use_pca` parameter to HAAMAnalysis
2. Add `features` and `feature_names` parameters
3. Modify initialization logic for BWS path
4. Update `fit_debiased_lasso` to use `self.features`

### Phase 2: Visualization Updates (Day 2)
1. Modify coefficient grid to show feature names
2. Add attribute grouping (content/style)
3. Create BWS-specific color schemes
4. Add tooltips with descriptions

### Phase 3: Testing & Validation (Day 3)
1. Test with BWS dataset (547 essays, 20 features)
2. Compare results with PCA approach
3. Verify interpretability improvements
4. Generate example outputs

### Phase 4: Documentation (Day 4)
1. Update docstrings for BWS mode
2. Create BWS-specific examples
3. Write comparison guide (PCA vs BWS)
4. Generate sample visualizations

---

## 8. Validation Strategy

### Comparison Tests:
1. **Consistency**: R² should be similar or better with BWS
2. **Interpretability**: Coefficients should match domain knowledge
3. **Stability**: Results robust across random seeds
4. **Sparsity**: LASSO should select meaningful subset

### Expected Results:
- Manual Labor: Negative for all outcomes (validates)
- Vocabulary Complexity: Positive for human ratings
- Aspirational: Positive for AI ratings
- Grammar/Eloquence: Important for human perception

---

## 9. Minimal Implementation

For fastest results, create a standalone script that:
1. Loads BWS data
2. Manually standardizes features
3. Runs debiased LASSO directly
4. Calculates HAAM metrics
5. Creates simple visualizations

This avoids modifying the package initially while testing the concept.

---

## 10. Future Extensions

1. **Mixed Mode**: Some PCA features + some BWS features
2. **Hierarchical Features**: Group-level LASSO
3. **Interactive Selection**: Choose which BWS features to include
4. **Causal Graphs**: Show relationships between BWS attributes
5. **Automated Interpretation**: Generate narrative summaries

---

*This plan enables HAAM to work with interpretable BWS features while maintaining all its analytical power and beautiful visualizations.*