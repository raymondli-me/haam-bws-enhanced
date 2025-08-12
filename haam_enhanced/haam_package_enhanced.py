"""
Enhanced HAAM Package with Complete Post-LASSO Statistics
==========================================================
Includes standard errors, p-values, confidence intervals, PoMA, and DML coefficients.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LassoCV
from sklearn.model_selection import KFold
import statsmodels.api as sm
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

class HAAMAnalysisEnhanced:
    """
    Enhanced HAAM Analysis with complete statistical outputs.
    """
    
    def __init__(self, 
                 criterion: np.ndarray,
                 ai_judgment: np.ndarray, 
                 human_judgment: np.ndarray,
                 features: np.ndarray,
                 feature_names: list = None,
                 standardize: bool = True,
                 sample_split_post_lasso: bool = True,
                 random_state: int = 42):
        """
        Initialize Enhanced HAAM Analysis.
        
        Parameters
        ----------
        criterion : np.ndarray
            Ground truth variable (Y)
        ai_judgment : np.ndarray
            AI predictions
        human_judgment : np.ndarray
            Human ratings
        features : np.ndarray
            Feature matrix (can be PCA components or BWS scores)
        feature_names : list
            Names of features for output
        standardize : bool
            Whether to standardize features
        sample_split_post_lasso : bool
            Whether to use sample splitting for post-LASSO inference (default=True).
            If True: Uses sample splitting for valid inference (debiased LASSO)
            If False: Uses full sample OLS on selected features (may have selection bias)
        random_state : int
            Random seed
        """
        self.criterion = criterion
        self.ai_judgment = ai_judgment
        self.human_judgment = human_judgment
        self.features = features
        self.n_features = features.shape[1]
        self.feature_names = feature_names or [f'Feature_{i+1}' for i in range(self.n_features)]
        self.standardize = standardize
        self.sample_split_post_lasso = sample_split_post_lasso
        self.random_state = random_state
        
        # Standardize features if requested
        if self.standardize:
            scaler = StandardScaler()
            self.features_std = scaler.fit_transform(self.features)
        else:
            self.features_std = self.features
        
        # Initialize results storage
        self.results = {
            'post_lasso': {},
            'dml_coefficients': {},
            'mediation': {},
            'residual_correlations': {},
            'policy_similarities': {}
        }
    
    def fit_all_models(self):
        """
        Fit all models and calculate comprehensive statistics.
        """
        print("\n" + "="*60)
        print("ENHANCED HAAM ANALYSIS WITH COMPLETE STATISTICS")
        print("="*60)
        
        # Fit post-LASSO models for each outcome
        outcomes = {
            'Y': self.criterion,
            'AI': self.ai_judgment,
            'HU': self.human_judgment
        }
        
        for outcome_name, outcome_values in outcomes.items():
            print(f"\n{outcome_name} Model:")
            print("-"*40)
            
            # Remove NaN values
            mask = ~np.isnan(outcome_values)
            if mask.sum() < 50:
                print(f"  Insufficient data (n={mask.sum()})")
                continue
            
            X = self.features_std[mask]
            y = outcome_values[mask]
            
            # Fit enhanced post-LASSO model
            results = self._fit_enhanced_post_lasso(X, y, outcome_name)
            self.results['post_lasso'][outcome_name] = results
            
            # Display summary
            self._display_model_summary(outcome_name, results)
        
        # Calculate DML coefficients for causal effects
        self._calculate_dml_effects()
        
        # Calculate mediation (PoMA)
        self._calculate_mediation()
        
        # Calculate residual correlations
        self._calculate_residual_correlations()
        
        # Calculate policy similarities
        self._calculate_policy_similarities()
        
        return self.results
    
    def _fit_enhanced_post_lasso(self, X, y, outcome_name):
        """
        Fit post-LASSO with complete statistics.
        Uses sample splitting if self.sample_split_post_lasso=True (default).
        """
        n_samples, n_features = X.shape
        
        # Standardize y
        y_scaler = StandardScaler()
        y_std = y_scaler.fit_transform(y.reshape(-1, 1)).ravel()
        
        # Decide whether to use sample splitting based on flag and sample size
        use_splitting = self.sample_split_post_lasso and n_samples >= 100
        
        if use_splitting:
            np.random.seed(self.random_state)
            indices = np.random.permutation(n_samples)
            n_half = n_samples // 2
            split1_idx = indices[:n_half]
            split2_idx = indices[n_half:]
            
            # Stage 1: LASSO on first half
            X_split1 = X[split1_idx]
            y_split1 = y_std[split1_idx]
            
            lasso = LassoCV(cv=5, max_iter=10000, random_state=self.random_state)
            lasso.fit(X_split1, y_split1)
            
            # Get selected features
            selected = np.where(np.abs(lasso.coef_) > 1e-10)[0]
            n_selected = len(selected)
            
            # Stage 2: OLS on second half with selected features
            if n_selected > 0:
                X_split2 = X[split2_idx][:, selected]
                y_split2 = y_std[split2_idx]
                
                # Fit OLS with robust standard errors
                X_split2_const = sm.add_constant(X_split2)
                ols_model = sm.OLS(y_split2, X_split2_const)
                ols_result = ols_model.fit(cov_type='HC3')  # Heteroskedasticity-robust SEs
                
                # Extract full statistics
                coefficients = np.zeros(n_features)
                std_errors = np.zeros(n_features)
                t_stats = np.zeros(n_features)
                p_values = np.ones(n_features)  # Default to 1 (not significant)
                ci_lower = np.zeros(n_features)
                ci_upper = np.zeros(n_features)
                
                # Fill in values for selected features
                coefficients[selected] = ols_result.params[1:]  # Skip intercept
                std_errors[selected] = ols_result.bse[1:]
                t_stats[selected] = ols_result.tvalues[1:]
                p_values[selected] = ols_result.pvalues[1:]
                
                # 95% confidence intervals
                conf_int = ols_result.conf_int(alpha=0.05)
                ci_lower[selected] = conf_int[1:, 0]
                ci_upper[selected] = conf_int[1:, 1]
                
                # Model statistics
                r2 = ols_result.rsquared
                r2_adj = ols_result.rsquared_adj
                f_stat = ols_result.fvalue
                f_pvalue = ols_result.f_pvalue
                aic = ols_result.aic
                bic = ols_result.bic
                
            else:
                # No features selected
                coefficients = np.zeros(n_features)
                std_errors = np.zeros(n_features)
                t_stats = np.zeros(n_features)
                p_values = np.ones(n_features)
                ci_lower = np.zeros(n_features)
                ci_upper = np.zeros(n_features)
                r2 = r2_adj = f_stat = f_pvalue = aic = bic = 0
                ols_result = None
        
        else:
            # Not using sample splitting - fit on full sample
            # Step 1: Run LASSO to select features
            lasso = LassoCV(cv=5, max_iter=10000, random_state=self.random_state)
            lasso.fit(X, y_std)
            selected = np.where(np.abs(lasso.coef_) > 1e-10)[0]
            n_selected = len(selected)
            
            # Step 2: Run OLS on selected features using full sample
            if n_selected > 0:
                X_selected = X[:, selected]
                X_selected_const = sm.add_constant(X_selected)
                ols_model = sm.OLS(y_std, X_selected_const)
                ols_result = ols_model.fit(cov_type='HC3')  # Heteroskedasticity-robust SEs
                
                # Extract full statistics
                coefficients = np.zeros(n_features)
                std_errors = np.zeros(n_features)
                t_stats = np.zeros(n_features)
                p_values = np.ones(n_features)
                ci_lower = np.zeros(n_features)
                ci_upper = np.zeros(n_features)
                
                coefficients[selected] = ols_result.params[1:]  # Skip intercept
                std_errors[selected] = ols_result.bse[1:]
                t_stats[selected] = ols_result.tvalues[1:]
                p_values[selected] = ols_result.pvalues[1:]
                
                # 95% confidence intervals
                conf_int = ols_result.conf_int(alpha=0.05)
                ci_lower[selected] = conf_int[1:, 0]
                ci_upper[selected] = conf_int[1:, 1]
                
                # Model statistics
                r2 = ols_result.rsquared
                r2_adj = ols_result.rsquared_adj
                f_stat = ols_result.fvalue
                f_pvalue = ols_result.f_pvalue
                aic = ols_result.aic
                bic = ols_result.bic
            else:
                # No features selected
                coefficients = std_errors = t_stats = np.zeros(n_features)
                p_values = np.ones(n_features)
                ci_lower = ci_upper = np.zeros(n_features)
                r2 = r2_adj = f_stat = f_pvalue = aic = bic = 0
                ols_result = None
        
        # Calculate cross-validated R²
        r2_cv = self._calculate_cv_r2(X, y_std, selected)
        
        return {
            'coefficients': coefficients,
            'std_errors': std_errors,
            't_stats': t_stats,
            'p_values': p_values,
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'selected': selected,
            'n_selected': len(selected),
            'n_samples': n_samples,
            'r2': r2,
            'r2_adj': r2_adj,
            'r2_cv': r2_cv,
            'f_stat': f_stat,
            'f_pvalue': f_pvalue,
            'aic': aic,
            'bic': bic,
            'lasso_alpha': lasso.alpha_ if 'lasso' in locals() else None,
            'ols_result': ols_result
        }
    
    def _calculate_cv_r2(self, X, y, selected):
        """Calculate cross-validated R²."""
        if len(selected) == 0:
            return 0.0
        
        kf = KFold(n_splits=5, shuffle=True, random_state=self.random_state)
        cv_scores = []
        
        for train_idx, test_idx in kf.split(X):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            
            X_train_sel = X_train[:, selected]
            X_test_sel = X_test[:, selected]
            
            if X_train_sel.shape[1] > 0:
                ols = sm.OLS(y_train, sm.add_constant(X_train_sel))
                ols_fit = ols.fit()
                y_pred = ols_fit.predict(sm.add_constant(X_test_sel))
                
                ss_res = np.sum((y_test - y_pred) ** 2)
                ss_tot = np.sum((y_test - y_test.mean()) ** 2)
                r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
                cv_scores.append(r2)
        
        return np.mean(cv_scores) if cv_scores else 0.0
    
    def _calculate_dml_effects(self):
        """
        Calculate DML (Double Machine Learning) coefficients for causal effects.
        """
        print("\n" + "="*60)
        print("DML CAUSAL EFFECTS")
        print("="*60)
        
        # Y → AI effect
        self._calculate_single_dml('Y', 'AI', self.criterion, self.ai_judgment)
        
        # Y → HU effect
        self._calculate_single_dml('Y', 'HU', self.criterion, self.human_judgment)
        
        # HU → AI effect
        self._calculate_single_dml('HU', 'AI', self.human_judgment, self.ai_judgment)
    
    def _calculate_single_dml(self, treatment_name, outcome_name, treatment_var, outcome_var):
        """
        Calculate single DML effect using the selected features from post-LASSO.
        This matches the original HAAM methodology.
        """
        # Remove observations with NaN in either variable
        mask = ~np.isnan(treatment_var) & ~np.isnan(outcome_var)
        if mask.sum() < 50:
            print(f"\n{treatment_name} → {outcome_name}: Insufficient data")
            return
        
        X = self.features_std[mask]
        T = treatment_var[mask]  # Treatment
        Y = outcome_var[mask]    # Outcome
        n = len(T)
        
        # Get selected features from post-LASSO models
        # Use the features selected for predicting the treatment and outcome
        T_selected = []
        Y_selected = []
        
        # Map variable names to results keys
        var_map = {'Y': 'Y', 'AI': 'AI', 'HU': 'HU'}
        
        if treatment_name in var_map and var_map[treatment_name] in self.results['post_lasso']:
            T_selected = self.results['post_lasso'][var_map[treatment_name]]['selected']
        
        if outcome_name in var_map and var_map[outcome_name] in self.results['post_lasso']:
            Y_selected = self.results['post_lasso'][var_map[outcome_name]]['selected']
        
        # Standardize
        T_scaler = StandardScaler()
        Y_scaler = StandardScaler()
        T_std = T_scaler.fit_transform(T.reshape(-1, 1)).ravel()
        Y_std = Y_scaler.fit_transform(Y.reshape(-1, 1)).ravel()
        
        # Cross-fitting with K=5 folds (matching original HAAM)
        kf = KFold(n_splits=5, shuffle=True, random_state=self.random_state)
        theta_list = []
        residuals_T_all = np.zeros(n)
        residuals_Y_all = np.zeros(n)
        
        for train_idx, test_idx in kf.split(X):
            # Split data
            X_train, X_test = X[train_idx], X[test_idx]
            T_train, T_test = T_std[train_idx], T_std[test_idx]
            Y_train, Y_test = Y_std[train_idx], Y_std[test_idx]
            
            # Get residuals for Treatment using selected features
            if len(T_selected) > 0:
                X_T_train = X_train[:, T_selected]
                X_T_test = X_test[:, T_selected]
                
                # Fit OLS on train with selected features
                model_T = sm.OLS(T_train, sm.add_constant(X_T_train)).fit()
                # Predict on test
                T_pred = model_T.predict(sm.add_constant(X_T_test))
                residuals_T = T_test - T_pred
            else:
                # No features selected - residuals are just the standardized values
                residuals_T = T_test
            
            # Get residuals for Outcome using selected features
            if len(Y_selected) > 0:
                X_Y_train = X_train[:, Y_selected]
                X_Y_test = X_test[:, Y_selected]
                
                # Fit OLS on train with selected features
                model_Y = sm.OLS(Y_train, sm.add_constant(X_Y_train)).fit()
                # Predict on test
                Y_pred = model_Y.predict(sm.add_constant(X_Y_test))
                residuals_Y = Y_test - Y_pred
            else:
                # No features selected - residuals are just the standardized values
                residuals_Y = Y_test
            
            # Store residuals for variance calculation
            residuals_T_all[test_idx] = residuals_T
            residuals_Y_all[test_idx] = residuals_Y
            
            # Residual-on-residual regression for this fold
            if len(residuals_T) > 10:  # Need enough test samples
                ols = sm.OLS(residuals_Y, sm.add_constant(residuals_T))
                ols_fit = ols.fit()
                theta_list.append(ols_fit.params[1])
        
        # DML estimator: average across folds
        if theta_list:
            theta_dml = np.mean(theta_list)
            
            # Calculate robust standard error (following Chernozhukov et al. 2018)
            # This is the sandwich estimator for DML
            psi = (residuals_T_all * residuals_Y_all) - (theta_dml * residuals_T_all**2)
            variance = (1/n) * np.sum(psi**2) / (np.mean(residuals_T_all**2)**2)
            se_dml = np.sqrt(variance / n)
            
            # Calculate statistics
            t_stat = theta_dml / se_dml if se_dml > 0 else 0
            p_value = 2 * stats.norm.cdf(-np.abs(t_stat))
            ci_lower = theta_dml - 1.96 * se_dml
            ci_upper = theta_dml + 1.96 * se_dml
        else:
            theta_dml = 0.0
            se_dml = 0.0
            t_stat = 0.0
            p_value = 1.0
            ci_lower = 0.0
            ci_upper = 0.0
        
        # Store results
        effect_key = f'{treatment_name}_{outcome_name}'
        self.results['dml_coefficients'][effect_key] = {
            'coefficient': theta_dml,
            'se': se_dml,
            't_stat': t_stat,
            'p_value': p_value,
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'n': n,
            'n_features_treatment': len(T_selected),
            'n_features_outcome': len(Y_selected)
        }
        
        # Display
        print(f"\n{treatment_name} → {outcome_name}:")
        print(f"  DML coefficient: {theta_dml:.4f}")
        print(f"  Standard error: {se_dml:.4f}")
        print(f"  t-statistic: {t_stat:.3f}")
        print(f"  p-value: {p_value:.4f}")
        print(f"  95% CI: [{ci_lower:.4f}, {ci_upper:.4f}]")
        print(f"  Sample size: {n}")
        print(f"  Features used: {len(T_selected)} for {treatment_name}, {len(Y_selected)} for {outcome_name}")
    
    def _calculate_mediation(self):
        """
        Calculate Proportion of Mediation Accounted for (PoMA).
        """
        print("\n" + "="*60)
        print("MEDIATION ANALYSIS (PoMA)")
        print("="*60)
        
        # For Y → AI mediated by features
        if 'Y_AI' in self.results['dml_coefficients']:
            total_effect = self.results['dml_coefficients']['Y_AI']['coefficient']
            
            # Calculate direct effect (controlling for features)
            mask = ~np.isnan(self.criterion) & ~np.isnan(self.ai_judgment)
            if mask.sum() > 50:
                # Get residuals after controlling for features
                X = self.features_std[mask]
                Y = StandardScaler().fit_transform(self.criterion[mask].reshape(-1, 1)).ravel()
                AI = StandardScaler().fit_transform(self.ai_judgment[mask].reshape(-1, 1)).ravel()
                
                # Partial out features from both
                lasso_Y = LassoCV(cv=5, max_iter=5000, random_state=self.random_state)
                lasso_Y.fit(X, Y)
                Y_resid = Y - lasso_Y.predict(X)
                
                lasso_AI = LassoCV(cv=5, max_iter=5000, random_state=self.random_state)
                lasso_AI.fit(X, AI)
                AI_resid = AI - lasso_AI.predict(X)
                
                # Direct effect
                direct_ols = sm.OLS(AI_resid, sm.add_constant(Y_resid))
                direct_fit = direct_ols.fit()
                direct_effect = direct_fit.params[1] if len(direct_fit.params) > 1 else 0
                
                # Calculate PoMA
                indirect_effect = total_effect - direct_effect
                poma = (indirect_effect / total_effect * 100) if abs(total_effect) > 0.001 else 0
                
                self.results['mediation']['Y_AI'] = {
                    'total_effect': total_effect,
                    'direct_effect': direct_effect,
                    'indirect_effect': indirect_effect,
                    'poma': poma
                }
                
                print(f"\nY → AI mediation:")
                print(f"  Total effect: {total_effect:.4f}")
                print(f"  Direct effect: {direct_effect:.4f}")
                print(f"  Indirect effect: {indirect_effect:.4f}")
                print(f"  PoMA: {poma:.1f}%")
        
        # Similar for Y → HU
        if 'Y_HU' in self.results['dml_coefficients']:
            total_effect = self.results['dml_coefficients']['Y_HU']['coefficient']
            
            mask = ~np.isnan(self.criterion) & ~np.isnan(self.human_judgment)
            if mask.sum() > 50:
                X = self.features_std[mask]
                Y = StandardScaler().fit_transform(self.criterion[mask].reshape(-1, 1)).ravel()
                HU = StandardScaler().fit_transform(self.human_judgment[mask].reshape(-1, 1)).ravel()
                
                lasso_Y = LassoCV(cv=5, max_iter=5000, random_state=self.random_state)
                lasso_Y.fit(X, Y)
                Y_resid = Y - lasso_Y.predict(X)
                
                lasso_HU = LassoCV(cv=5, max_iter=5000, random_state=self.random_state)
                lasso_HU.fit(X, HU)
                HU_resid = HU - lasso_HU.predict(X)
                
                direct_ols = sm.OLS(HU_resid, sm.add_constant(Y_resid))
                direct_fit = direct_ols.fit()
                direct_effect = direct_fit.params[1] if len(direct_fit.params) > 1 else 0
                
                indirect_effect = total_effect - direct_effect
                poma = (indirect_effect / total_effect * 100) if abs(total_effect) > 0.001 else 0
                
                self.results['mediation']['Y_HU'] = {
                    'total_effect': total_effect,
                    'direct_effect': direct_effect,
                    'indirect_effect': indirect_effect,
                    'poma': poma
                }
                
                print(f"\nY → HU mediation:")
                print(f"  Total effect: {total_effect:.4f}")
                print(f"  Direct effect: {direct_effect:.4f}")
                print(f"  Indirect effect: {indirect_effect:.4f}")
                print(f"  PoMA: {poma:.1f}%")
    
    def _calculate_residual_correlations(self):
        """Calculate residual correlations after controlling for features."""
        print("\n" + "="*60)
        print("RESIDUAL CORRELATIONS")
        print("="*60)
        
        # Calculate residuals for each outcome
        residuals = {}
        
        for outcome_name, outcome_var in [('Y', self.criterion), 
                                          ('AI', self.ai_judgment), 
                                          ('HU', self.human_judgment)]:
            if outcome_name in self.results['post_lasso']:
                mask = ~np.isnan(outcome_var)
                X = self.features_std[mask]
                y = StandardScaler().fit_transform(outcome_var[mask].reshape(-1, 1)).ravel()
                
                # Get predictions
                coefs = self.results['post_lasso'][outcome_name]['coefficients']
                y_pred = X @ coefs
                residuals[outcome_name] = y - y_pred
        
        # Calculate pairwise correlations
        for pair in [('AI', 'HU'), ('Y', 'AI'), ('Y', 'HU')]:
            if pair[0] in residuals and pair[1] in residuals:
                # Need aligned samples
                var1 = {'Y': self.criterion, 'AI': self.ai_judgment, 'HU': self.human_judgment}[pair[0]]
                var2 = {'Y': self.criterion, 'AI': self.ai_judgment, 'HU': self.human_judgment}[pair[1]]
                mask = ~np.isnan(var1) & ~np.isnan(var2)
                
                if mask.sum() > 10:
                    X = self.features_std[mask]
                    
                    # Recalculate residuals for aligned samples
                    y1 = StandardScaler().fit_transform(var1[mask].reshape(-1, 1)).ravel()
                    y2 = StandardScaler().fit_transform(var2[mask].reshape(-1, 1)).ravel()
                    
                    pred1 = X @ self.results['post_lasso'][pair[0]]['coefficients']
                    pred2 = X @ self.results['post_lasso'][pair[1]]['coefficients']
                    
                    resid1 = y1 - pred1
                    resid2 = y2 - pred2
                    
                    corr = np.corrcoef(resid1, resid2)[0, 1]
                    
                    self.results['residual_correlations'][f'{pair[0]}_{pair[1]}'] = corr
                    print(f"  C({pair[0]},{pair[1]}) = {corr:.4f}")
    
    def _calculate_policy_similarities(self):
        """Calculate prediction correlations."""
        print("\n" + "="*60)
        print("POLICY SIMILARITIES")
        print("="*60)
        
        predictions = {}
        for outcome_name in ['Y', 'AI', 'HU']:
            if outcome_name in self.results['post_lasso']:
                predictions[outcome_name] = self.features_std @ self.results['post_lasso'][outcome_name]['coefficients']
        
        for pair in [('Y', 'AI'), ('Y', 'HU'), ('AI', 'HU')]:
            if pair[0] in predictions and pair[1] in predictions:
                corr = np.corrcoef(predictions[pair[0]], predictions[pair[1]])[0, 1]
                self.results['policy_similarities'][f'{pair[0]}_{pair[1]}'] = corr
                print(f"  r({pair[0]},{pair[1]}) = {corr:.4f}")
    
    def _display_model_summary(self, outcome_name, results):
        """Display comprehensive model summary."""
        print(f"\n  Sample size: {results['n_samples']}")
        print(f"  Features selected: {results['n_selected']}/{self.n_features}")
        print(f"  Method: {'Sample-split debiased' if self.sample_split_post_lasso else 'Full-sample OLS'}")
        print(f"  R² (in-sample): {results['r2']:.4f}")
        print(f"  R² (adjusted): {results['r2_adj']:.4f}")
        print(f"  R² (CV): {results['r2_cv']:.4f}")
        print(f"  F-statistic: {results['f_stat']:.3f} (p={results['f_pvalue']:.4f})")
        
        if results['n_selected'] > 0:
            print(f"\n  Significant features (p<0.05):")
            selected = results['selected']
            for idx in selected:
                if results['p_values'][idx] < 0.05:
                    print(f"    {self.feature_names[idx]:20s}: β={results['coefficients'][idx]:+.4f} "
                          f"(SE={results['std_errors'][idx]:.4f}, p={results['p_values'][idx]:.4f})")
    
    def export_to_csv(self, filename='haam_full_results.csv'):
        """
        Export all coefficient statistics to CSV.
        """
        rows = []
        
        for outcome_name in ['Y', 'AI', 'HU']:
            if outcome_name not in self.results['post_lasso']:
                continue
                
            res = self.results['post_lasso'][outcome_name]
            
            for i in range(self.n_features):
                row = {
                    'outcome': outcome_name,
                    'feature': self.feature_names[i],
                    'coefficient': res['coefficients'][i],
                    'std_error': res['std_errors'][i],
                    't_stat': res['t_stats'][i],
                    'p_value': res['p_values'][i],
                    'ci_lower': res['ci_lower'][i],
                    'ci_upper': res['ci_upper'][i],
                    'selected': 1 if i in res['selected'] else 0,
                    'significant': 1 if res['p_values'][i] < 0.05 else 0
                }
                rows.append(row)
        
        df = pd.DataFrame(rows)
        df.to_csv(filename, index=False)
        print(f"\nFull results exported to: {filename}")
        
        # Also export DML coefficients
        if self.results['dml_coefficients']:
            dml_rows = []
            for effect, stats in self.results['dml_coefficients'].items():
                row = {
                    'effect': effect,
                    'dml_coefficient': stats['coefficient'],
                    'se': stats['se'],
                    't_stat': stats['t_stat'],
                    'p_value': stats['p_value'],
                    'ci_lower': stats['ci_lower'],
                    'ci_upper': stats['ci_upper'],
                    'n': stats['n']
                }
                dml_rows.append(row)
            
            dml_df = pd.DataFrame(dml_rows)
            dml_filename = filename.replace('.csv', '_dml.csv')
            dml_df.to_csv(dml_filename, index=False)
            print(f"DML coefficients exported to: {dml_filename}")
        
        # Export mediation results
        if self.results['mediation']:
            med_rows = []
            for path, stats in self.results['mediation'].items():
                row = {
                    'path': path,
                    'total_effect': stats['total_effect'],
                    'direct_effect': stats['direct_effect'],
                    'indirect_effect': stats['indirect_effect'],
                    'poma_percent': stats['poma']
                }
                med_rows.append(row)
            
            med_df = pd.DataFrame(med_rows)
            med_filename = filename.replace('.csv', '_mediation.csv')
            med_df.to_csv(med_filename, index=False)
            print(f"Mediation results exported to: {med_filename}")
        
        return df