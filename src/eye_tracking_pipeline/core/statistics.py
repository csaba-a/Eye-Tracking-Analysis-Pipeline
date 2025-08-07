"""
Statistics module for eye-tracking analysis.
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Tuple, Optional, Any, Union
from scipy import stats
from scipy.stats import ttest_ind, ttest_rel, f_oneway, pearsonr, spearmanr
from scipy.stats import mannwhitneyu, wilcoxon, kruskal
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from ..utils.config import Config

logger = logging.getLogger(__name__)


class Statistics:
    """
    Statistics module for eye-tracking analysis.
    
    Performs statistical analysis and group-level comparisons.
    """
    
    def __init__(self, config: Config):
        """
        Initialize statistics module.
        
        Args:
            config: Configuration object
        """
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Get statistics parameters
        self.stats_params = config.get('statistics', {})
        self.alpha = self.stats_params.get('alpha', 0.05)
        self.correction_method = self.stats_params.get('multiple_comparison_correction', 'fdr_bh')
        self.effect_size_method = self.stats_params.get('effect_size_method', 'cohens_d')
        self.bootstrap_samples = self.stats_params.get('bootstrap_samples', 1000)
    
    def group_analysis(self, batch_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Perform group-level statistical analysis.
        
        Args:
            batch_results: List of results from batch processing
            
        Returns:
            Dictionary containing group statistics
        """
        self.logger.info("Performing group-level statistical analysis")
        
        # Extract successful subjects
        successful_results = [r for r in batch_results if 'error' not in r]
        
        if not successful_results:
            raise ValueError("No successful subjects found for group analysis")
        
        # Extract metrics for group analysis
        group_data = self._extract_group_data(successful_results)
        
        # Perform statistical tests
        descriptive_stats = self._calculate_descriptive_statistics(group_data)
        inferential_stats = self._perform_inferential_statistics(group_data)
        correlation_analysis = self._perform_correlation_analysis(group_data)
        
        # Compile results
        group_stats = {
            'n_subjects': len(successful_results),
            'subject_ids': [r['subject_id'] for r in successful_results],
            'descriptive_statistics': descriptive_stats,
            'inferential_statistics': inferential_stats,
            'correlation_analysis': correlation_analysis,
            'group_data': group_data
        }
        
        self.logger.info(f"Group analysis completed for {len(successful_results)} subjects")
        return group_stats
    
    def _extract_group_data(self, successful_results: List[Dict[str, Any]]) -> Dict[str, List[float]]:
        """Extract metrics from all subjects for group analysis."""
        group_data = {
            'fixation_distance': [],
            'fixation_percentage': [],
            'pupil_amplitude': [],
            'pupil_peak_time': [],
            'saccade_duration': [],
            'saccade_amplitude': [],
            'saccade_rate': [],
            'quality_score': []
        }
        
        for result in successful_results:
            subject_id = result.get('subject_id', 'Unknown')
            
            # Extract metrics from analysis results
            if 'analysis_results' in result:
                analysis_results = result['analysis_results']
                
                for session_name, session_results in analysis_results.items():
                    # Fixation metrics
                    if 'fixation_analysis' in session_results:
                        fixation_metrics = session_results['fixation_analysis'].get('fixation_metrics', {})
                        group_data['fixation_distance'].append(
                            fixation_metrics.get('mean_distance_from_center', np.nan)
                        )
                        group_data['fixation_percentage'].append(
                            fixation_metrics.get('percent_within_fixation_window', np.nan)
                        )
                    
                    # Pupil metrics
                    if 'pupil_analysis' in session_results:
                        pupil_metrics = session_results['pupil_analysis'].get('pupil_metrics', {})
                        group_data['pupil_amplitude'].append(
                            pupil_metrics.get('response_amplitude', np.nan)
                        )
                        group_data['pupil_peak_time'].append(
                            pupil_metrics.get('peak_time', np.nan)
                        )
                    
                    # Saccade metrics
                    if 'saccade_analysis' in session_results:
                        saccade_metrics = session_results['saccade_analysis'].get('saccade_metrics', {})
                        group_data['saccade_duration'].append(
                            saccade_metrics.get('mean_duration', np.nan)
                        )
                        group_data['saccade_amplitude'].append(
                            saccade_metrics.get('mean_amplitude', np.nan)
                        )
                        group_data['saccade_rate'].append(
                            saccade_metrics.get('saccade_rate', np.nan)
                        )
            
            # Quality score
            if 'quality_results' in result:
                quality_results = result['quality_results']
                for session_name, session_quality in quality_results.items():
                    overall_quality = session_quality.get('overall_quality', {})
                    group_data['quality_score'].append(
                        overall_quality.get('score', np.nan)
                    )
        
        return group_data
    
    def _calculate_descriptive_statistics(self, group_data: Dict[str, List[float]]) -> Dict[str, Dict[str, float]]:
        """Calculate descriptive statistics for all metrics."""
        descriptive_stats = {}
        
        for metric_name, values in group_data.items():
            # Remove NaN values
            clean_values = [v for v in values if not np.isnan(v)]
            
            if len(clean_values) > 0:
                descriptive_stats[metric_name] = {
                    'n': len(clean_values),
                    'mean': np.mean(clean_values),
                    'std': np.std(clean_values),
                    'median': np.median(clean_values),
                    'min': np.min(clean_values),
                    'max': np.max(clean_values),
                    'q25': np.percentile(clean_values, 25),
                    'q75': np.percentile(clean_values, 75),
                    'skewness': stats.skew(clean_values),
                    'kurtosis': stats.kurtosis(clean_values)
                }
            else:
                descriptive_stats[metric_name] = {
                    'n': 0,
                    'mean': np.nan,
                    'std': np.nan,
                    'median': np.nan,
                    'min': np.nan,
                    'max': np.nan,
                    'q25': np.nan,
                    'q75': np.nan,
                    'skewness': np.nan,
                    'kurtosis': np.nan
                }
        
        return descriptive_stats
    
    def _perform_inferential_statistics(self, group_data: Dict[str, List[float]]) -> Dict[str, Dict[str, Any]]:
        """Perform inferential statistical tests."""
        inferential_stats = {}
        
        # Test for normality
        normality_tests = {}
        for metric_name, values in group_data.items():
            clean_values = [v for v in values if not np.isnan(v)]
            if len(clean_values) > 3:
                # Shapiro-Wilk test for normality
                shapiro_stat, shapiro_p = stats.shapiro(clean_values)
                normality_tests[metric_name] = {
                    'shapiro_statistic': shapiro_stat,
                    'shapiro_p_value': shapiro_p,
                    'is_normal': shapiro_p > self.alpha
                }
        
        inferential_stats['normality_tests'] = normality_tests
        
        # Perform correlation analysis between metrics
        correlations = {}
        metric_names = list(group_data.keys())
        
        for i, metric1 in enumerate(metric_names):
            for j, metric2 in enumerate(metric_names[i+1:], i+1):
                values1 = [v for v in group_data[metric1] if not np.isnan(v)]
                values2 = [v for v in group_data[metric2] if not np.isnan(v)]
                
                # Use minimum length
                min_len = min(len(values1), len(values2))
                if min_len > 3:
                    values1 = values1[:min_len]
                    values2 = values2[:min_len]
                    
                    # Pearson correlation
                    pearson_r, pearson_p = pearsonr(values1, values2)
                    
                    # Spearman correlation
                    spearman_r, spearman_p = spearmanr(values1, values2)
                    
                    correlations[f"{metric1}_vs_{metric2}"] = {
                        'pearson_r': pearson_r,
                        'pearson_p': pearson_p,
                        'spearman_r': spearman_r,
                        'spearman_p': spearman_p,
                        'n': min_len
                    }
        
        inferential_stats['correlations'] = correlations
        
        return inferential_stats
    
    def _perform_correlation_analysis(self, group_data: Dict[str, List[float]]) -> Dict[str, Any]:
        """Perform detailed correlation analysis."""
        # Create correlation matrix
        metric_names = list(group_data.keys())
        n_metrics = len(metric_names)
        
        # Prepare data for correlation matrix
        data_matrix = []
        valid_metric_names = []
        
        for metric_name in metric_names:
            values = [v for v in group_data[metric_name] if not np.isnan(v)]
            if len(values) > 3:
                data_matrix.append(values)
                valid_metric_names.append(metric_name)
        
        if len(data_matrix) < 2:
            return {'correlation_matrix': None, 'pca_results': None}
        
        # Pad arrays to same length
        max_len = max(len(arr) for arr in data_matrix)
        padded_matrix = []
        
        for arr in data_matrix:
            if len(arr) < max_len:
                # Pad with NaN
                padded_arr = arr + [np.nan] * (max_len - len(arr))
            else:
                padded_arr = arr
            padded_matrix.append(padded_arr)
        
        # Convert to DataFrame
        df = pd.DataFrame(padded_matrix).T
        df.columns = valid_metric_names
        
        # Calculate correlation matrix
        corr_matrix = df.corr()
        
        # Perform PCA
        pca_results = self._perform_pca(df)
        
        return {
            'correlation_matrix': corr_matrix.to_dict(),
            'pca_results': pca_results,
            'metric_names': valid_metric_names
        }
    
    def _perform_pca(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Perform Principal Component Analysis."""
        # Remove rows with NaN values
        clean_data = data.dropna()
        
        if len(clean_data) < 3:
            return None
        
        # Standardize data
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(clean_data)
        
        # Perform PCA
        pca = PCA()
        pca_result = pca.fit_transform(scaled_data)
        
        # Calculate explained variance
        explained_variance_ratio = pca.explained_variance_ratio_
        cumulative_variance = np.cumsum(explained_variance_ratio)
        
        # Get component loadings
        loadings = pd.DataFrame(
            pca.components_.T,
            columns=[f'PC{i+1}' for i in range(pca.n_components_)],
            index=clean_data.columns
        )
        
        return {
            'explained_variance_ratio': explained_variance_ratio.tolist(),
            'cumulative_variance': cumulative_variance.tolist(),
            'loadings': loadings.to_dict(),
            'n_components': pca.n_components_,
            'n_samples': len(clean_data)
        }
    
    def compare_groups(self, group1_data: List[float], 
                      group2_data: List[float],
                      group1_name: str = "Group1",
                      group2_name: str = "Group2",
                      test_type: str = "auto") -> Dict[str, Any]:
        """
        Compare two groups using appropriate statistical tests.
        
        Args:
            group1_data: Data for first group
            group2_data: Data for second group
            group1_name: Name of first group
            group2_name: Name of second group
            test_type: Type of test ('auto', 't-test', 'mann-whitney')
            
        Returns:
            Dictionary containing test results
        """
        # Remove NaN values
        group1_clean = [x for x in group1_data if not np.isnan(x)]
        group2_clean = [x for x in group2_data if not np.isnan(x)]
        
        if len(group1_clean) < 3 or len(group2_clean) < 3:
            return {
                'error': 'Insufficient data for statistical testing',
                'n_group1': len(group1_clean),
                'n_group2': len(group2_clean)
            }
        
        # Determine test type
        if test_type == "auto":
            # Test for normality
            _, p1 = stats.shapiro(group1_clean)
            _, p2 = stats.shapiro(group2_clean)
            
            if p1 > self.alpha and p2 > self.alpha:
                test_type = "t-test"
            else:
                test_type = "mann-whitney"
        
        # Perform statistical test
        if test_type == "t-test":
            # Independent t-test
            t_stat, p_value = ttest_ind(group1_clean, group2_clean)
            test_name = "Independent t-test"
        elif test_type == "mann-whitney":
            # Mann-Whitney U test
            u_stat, p_value = mannwhitneyu(group1_clean, group2_clean, alternative='two-sided')
            t_stat = u_stat
            test_name = "Mann-Whitney U test"
        else:
            raise ValueError(f"Unknown test type: {test_type}")
        
        # Calculate effect size
        effect_size = self._calculate_effect_size(group1_clean, group2_clean, test_type)
        
        # Calculate descriptive statistics
        desc_stats = {
            'group1': {
                'n': len(group1_clean),
                'mean': np.mean(group1_clean),
                'std': np.std(group1_clean),
                'median': np.median(group1_clean)
            },
            'group2': {
                'n': len(group2_clean),
                'mean': np.mean(group2_clean),
                'std': np.std(group2_clean),
                'median': np.median(group2_clean)
            }
        }
        
        return {
            'test_name': test_name,
            'test_statistic': t_stat,
            'p_value': p_value,
            'significant': p_value < self.alpha,
            'effect_size': effect_size,
            'descriptive_statistics': desc_stats,
            'group1_name': group1_name,
            'group2_name': group2_name,
            'alpha': self.alpha
        }
    
    def _calculate_effect_size(self, group1_data: List[float], 
                             group2_data: List[float],
                             test_type: str) -> float:
        """Calculate effect size."""
        if self.effect_size_method == 'cohens_d':
            # Cohen's d
            pooled_std = np.sqrt(((len(group1_data) - 1) * np.var(group1_data, ddof=1) +
                                 (len(group2_data) - 1) * np.var(group2_data, ddof=1)) /
                                (len(group1_data) + len(group2_data) - 2))
            
            if pooled_std == 0:
                return 0
            
            effect_size = (np.mean(group1_data) - np.mean(group2_data)) / pooled_std
            return effect_size
        
        elif self.effect_size_method == 'r':
            # Correlation coefficient effect size
            n1, n2 = len(group1_data), len(group2_data)
            t_stat, _ = ttest_ind(group1_data, group2_data)
            effect_size = t_stat / np.sqrt(t_stat**2 + n1 + n2 - 2)
            return effect_size
        
        else:
            raise ValueError(f"Unknown effect size method: {self.effect_size_method}")
    
    def bootstrap_confidence_interval(self, data: List[float],
                                   statistic_func: str = "mean",
                                   confidence_level: float = 0.95,
                                   n_bootstrap: int = None) -> Dict[str, float]:
        """
        Calculate bootstrap confidence interval.
        
        Args:
            data: Input data
            statistic_func: Statistic to calculate ('mean', 'median', 'std')
            confidence_level: Confidence level (e.g., 0.95 for 95%)
            n_bootstrap: Number of bootstrap samples
            
        Returns:
            Dictionary containing confidence interval
        """
        if n_bootstrap is None:
            n_bootstrap = self.bootstrap_samples
        
        # Remove NaN values
        clean_data = [x for x in data if not np.isnan(x)]
        
        if len(clean_data) < 3:
            return {
                'lower': np.nan,
                'upper': np.nan,
                'mean': np.nan,
                'n_samples': len(clean_data)
            }
        
        # Define statistic function
        if statistic_func == "mean":
            stat_func = np.mean
        elif statistic_func == "median":
            stat_func = np.median
        elif statistic_func == "std":
            stat_func = np.std
        else:
            raise ValueError(f"Unknown statistic function: {statistic_func}")
        
        # Perform bootstrap
        bootstrap_stats = []
        for _ in range(n_bootstrap):
            bootstrap_sample = np.random.choice(clean_data, size=len(clean_data), replace=True)
            bootstrap_stats.append(stat_func(bootstrap_sample))
        
        # Calculate confidence interval
        alpha = 1 - confidence_level
        lower_percentile = (alpha / 2) * 100
        upper_percentile = (1 - alpha / 2) * 100
        
        ci_lower = np.percentile(bootstrap_stats, lower_percentile)
        ci_upper = np.percentile(bootstrap_stats, upper_percentile)
        
        return {
            'lower': ci_lower,
            'upper': ci_upper,
            'mean': np.mean(bootstrap_stats),
            'n_samples': len(clean_data),
            'n_bootstrap': n_bootstrap,
            'confidence_level': confidence_level
        }
    
    def generate_statistical_report(self, group_stats: Dict[str, Any]) -> str:
        """Generate a human-readable statistical report."""
        report = f"""
Statistical Analysis Report
==========================

Sample Information:
- Number of subjects: {group_stats['n_subjects']}
- Subject IDs: {', '.join(group_stats['subject_ids'])}

Descriptive Statistics:
"""
        
        desc_stats = group_stats['descriptive_statistics']
        for metric_name, stats_dict in desc_stats.items():
            if stats_dict['n'] > 0:
                report += f"\n{metric_name.replace('_', ' ').title()}:\n"
                report += f"  - N: {stats_dict['n']}\n"
                report += f"  - Mean ± SD: {stats_dict['mean']:.3f} ± {stats_dict['std']:.3f}\n"
                report += f"  - Median: {stats_dict['median']:.3f}\n"
                report += f"  - Range: [{stats_dict['min']:.3f}, {stats_dict['max']:.3f}]\n"
        
        # Add correlation information
        if 'correlation_analysis' in group_stats:
            corr_analysis = group_stats['correlation_analysis']
            if corr_analysis['correlation_matrix'] is not None:
                report += "\n\nCorrelation Analysis:\n"
                report += "Significant correlations (p < 0.05):\n"
                
                correlations = group_stats['inferential_statistics']['correlations']
                for corr_name, corr_stats in correlations.items():
                    if corr_stats['pearson_p'] < self.alpha:
                        report += f"  - {corr_name}: r = {corr_stats['pearson_r']:.3f}, p = {corr_stats['pearson_p']:.3f}\n"
        
        return report 