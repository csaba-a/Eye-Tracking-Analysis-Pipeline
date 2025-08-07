"""
Quality control for eye-tracking data.
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Tuple, Optional, Any, Union
from scipy import stats

from ..utils.helpers import (
    calculate_distance_from_center, validate_data_quality,
    calculate_statistics, remove_outliers
)
from ..utils.config import Config

logger = logging.getLogger(__name__)


class QualityChecker:
    """
    Quality control for eye-tracking data.
    
    Assesses data quality and identifies problematic subjects/trials.
    """
    
    def __init__(self, config: Config):
        """
        Initialize quality checker.
        
        Args:
            config: Configuration object
        """
        self.config = config
        self.logger = logging.getLogger(__name__)
    
    def assess_quality(self, processed_data: Dict[str, Any], 
                      modality: str = "MEG") -> Dict[str, Any]:
        """
        Assess quality of processed data.
        
        Args:
            processed_data: Dictionary containing processed data
            modality: Data modality
            
        Returns:
            Dictionary containing quality assessment results
        """
        self.logger.info("Assessing data quality")
        
        # Extract data
        trial_data = processed_data['trial_data']
        trial_info = processed_data['trial_info']
        saccade_info = processed_data['saccade_info']
        analysis_params = processed_data['analysis_params']
        
        # Perform quality checks
        data_quality = self._assess_data_quality(trial_data, analysis_params)
        fixation_quality = self._assess_fixation_quality(trial_data, analysis_params)
        blink_quality = self._assess_blink_quality(trial_data, analysis_params)
        saccade_quality = self._assess_saccade_quality(saccade_info, trial_info, analysis_params)
        trial_quality = self._assess_trial_quality(trial_data, trial_info, analysis_params)
        
        # Overall quality assessment
        overall_quality = self._calculate_overall_quality(
            data_quality, fixation_quality, blink_quality, saccade_quality, trial_quality
        )
        
        # Compile results
        quality_results = {
            'data_quality': data_quality,
            'fixation_quality': fixation_quality,
            'blink_quality': blink_quality,
            'saccade_quality': saccade_quality,
            'trial_quality': trial_quality,
            'overall_quality': overall_quality,
            'quality_thresholds': self._get_quality_thresholds(),
            'modality': modality
        }
        
        self.logger.info(f"Quality assessment completed. Overall score: {overall_quality['score']:.2f}")
        return quality_results
    
    def _assess_data_quality(self, trial_data: List[pd.DataFrame],
                           params: Dict[str, Any]) -> Dict[str, Any]:
        """Assess overall data quality."""
        # Calculate missing data percentage
        total_points = 0
        missing_points = 0
        
        for trial_df in trial_data:
            # Check gaze data
            if 'left_x' in trial_df.columns:
                gaze_data = trial_df[['left_x', 'left_y']].values
            else:
                gaze_data = trial_df[['right_x', 'right_y']].values
            
            total_points += gaze_data.size
            missing_points += np.sum(np.isnan(gaze_data))
        
        missing_percentage = (missing_points / total_points) * 100 if total_points > 0 else 100
        
        # Check data consistency
        n_trials = len(trial_data)
        trial_lengths = [len(trial_df) for trial_df in trial_data]
        length_consistency = np.std(trial_lengths) / np.mean(trial_lengths) if np.mean(trial_lengths) > 0 else 1
        
        # Assess quality
        quality_thresholds = self._get_quality_thresholds()
        max_missing = quality_thresholds['max_missing_data'] * 100
        
        data_quality = {
            'missing_percentage': missing_percentage,
            'length_consistency': length_consistency,
            'n_trials': n_trials,
            'total_points': total_points,
            'missing_points': missing_points,
            'is_acceptable': missing_percentage <= max_missing and length_consistency < 0.1,
            'score': max(0, 1 - (missing_percentage / max_missing)) if max_missing > 0 else 0
        }
        
        return data_quality
    
    def _assess_fixation_quality(self, trial_data: List[pd.DataFrame],
                               params: Dict[str, Any]) -> Dict[str, Any]:
        """Assess fixation quality."""
        # Calculate fixation percentage
        fixation_window = params.get('fixation_window', 3.0)
        center = params.get('screen_center', [960, 540])
        
        total_points = 0
        fixation_points = 0
        
        for trial_df in trial_data:
            if 'left_x' in trial_df.columns and not trial_df['left_x'].isna().all():
                gaze_x = trial_df['left_x'].values
                gaze_y = trial_df['left_y'].values
            else:
                gaze_x = trial_df['right_x'].values
                gaze_y = trial_df['right_y'].values
            
            # Calculate distance from center
            distances = calculate_distance_from_center(gaze_x, gaze_y, center)
            valid_distances = distances[~np.isnan(distances)]
            
            total_points += len(valid_distances)
            fixation_points += np.sum(valid_distances <= fixation_window)
        
        fixation_percentage = (fixation_points / total_points) * 100 if total_points > 0 else 0
        
        # Assess quality
        quality_thresholds = self._get_quality_thresholds()
        min_fixation = quality_thresholds['min_fixation_percent'] * 100
        
        fixation_quality = {
            'fixation_percentage': fixation_percentage,
            'total_points': total_points,
            'fixation_points': fixation_points,
            'fixation_window_degrees': fixation_window,
            'is_acceptable': fixation_percentage >= min_fixation,
            'score': min(1, fixation_percentage / min_fixation) if min_fixation > 0 else 0
        }
        
        return fixation_quality
    
    def _assess_blink_quality(self, trial_data: List[pd.DataFrame],
                            params: Dict[str, Any]) -> Dict[str, Any]:
        """Assess blink quality."""
        # Count blink periods (NaN values in pupil data)
        total_points = 0
        blink_points = 0
        
        for trial_df in trial_data:
            if 'left_pupil' in trial_df.columns:
                pupil_data = trial_df['left_pupil'].values
            elif 'right_pupil' in trial_df.columns:
                pupil_data = trial_df['right_pupil'].values
            else:
                continue
            
            total_points += len(pupil_data)
            blink_points += np.sum(np.isnan(pupil_data))
        
        blink_percentage = (blink_points / total_points) * 100 if total_points > 0 else 0
        
        # Assess quality
        quality_thresholds = self._get_quality_thresholds()
        max_blink_rate = quality_thresholds['max_blink_rate'] * 100
        
        blink_quality = {
            'blink_percentage': blink_percentage,
            'total_points': total_points,
            'blink_points': blink_points,
            'is_acceptable': blink_percentage <= max_blink_rate,
            'score': max(0, 1 - (blink_percentage / max_blink_rate)) if max_blink_rate > 0 else 0
        }
        
        return blink_quality
    
    def _assess_saccade_quality(self, saccade_info: List[Dict],
                              trial_info: pd.DataFrame,
                              params: Dict[str, Any]) -> Dict[str, Any]:
        """Assess saccade quality."""
        if not saccade_info:
            return {
                'n_saccades': 0,
                'saccade_rate': 0,
                'is_acceptable': True,
                'score': 1.0
            }
        
        # Calculate saccade rate
        n_saccades = len(saccade_info)
        n_trials = len(trial_info)
        saccade_rate = n_saccades / n_trials if n_trials > 0 else 0
        
        # Analyze saccade characteristics
        saccade_df = pd.DataFrame(saccade_info)
        
        # Check for reasonable saccade parameters
        reasonable_duration = np.sum(
            (saccade_df['duration'] >= 0.01) & (saccade_df['duration'] <= 0.1)
        )
        reasonable_amplitude = np.sum(saccade_df['amplitude'] >= 0.5)
        
        duration_quality = reasonable_duration / n_saccades if n_saccades > 0 else 1
        amplitude_quality = reasonable_amplitude / n_saccades if n_saccades > 0 else 1
        
        # Assess quality
        saccade_quality = {
            'n_saccades': n_saccades,
            'saccade_rate': saccade_rate,
            'duration_quality': duration_quality,
            'amplitude_quality': amplitude_quality,
            'is_acceptable': duration_quality > 0.8 and amplitude_quality > 0.8,
            'score': (duration_quality + amplitude_quality) / 2
        }
        
        return saccade_quality
    
    def _assess_trial_quality(self, trial_data: List[pd.DataFrame],
                            trial_info: pd.DataFrame,
                            params: Dict[str, Any]) -> Dict[str, Any]:
        """Assess individual trial quality."""
        quality_thresholds = self._get_quality_thresholds()
        min_trials = quality_thresholds['min_trial_count']
        
        trial_qualities = []
        
        for i, trial_df in enumerate(trial_data):
            # Check trial length
            expected_length = params.get('trial_time_points', 1750)
            actual_length = len(trial_df)
            length_quality = 1 - abs(actual_length - expected_length) / expected_length
            
            # Check data completeness
            if 'left_x' in trial_df.columns:
                gaze_data = trial_df[['left_x', 'left_y']].values
            else:
                gaze_data = trial_df[['right_x', 'right_y']].values
            
            completeness = 1 - np.sum(np.isnan(gaze_data)) / gaze_data.size
            
            # Overall trial quality
            trial_quality = (length_quality + completeness) / 2
            trial_qualities.append(trial_quality)
        
        # Calculate trial quality statistics
        trial_qualities = np.array(trial_qualities)
        mean_quality = np.mean(trial_qualities)
        std_quality = np.std(trial_qualities)
        
        # Count acceptable trials
        acceptable_trials = np.sum(trial_qualities > 0.7)
        acceptable_percentage = (acceptable_trials / len(trial_qualities)) * 100
        
        trial_quality = {
            'n_trials': len(trial_data),
            'acceptable_trials': acceptable_trials,
            'acceptable_percentage': acceptable_percentage,
            'mean_trial_quality': mean_quality,
            'std_trial_quality': std_quality,
            'trial_qualities': trial_qualities.tolist(),
            'is_acceptable': len(trial_data) >= min_trials and acceptable_percentage >= 80,
            'score': min(1, acceptable_percentage / 80) if acceptable_percentage > 0 else 0
        }
        
        return trial_quality
    
    def _calculate_overall_quality(self, data_quality: Dict[str, Any],
                                 fixation_quality: Dict[str, Any],
                                 blink_quality: Dict[str, Any],
                                 saccade_quality: Dict[str, Any],
                                 trial_quality: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate overall quality score."""
        # Weighted average of individual quality scores
        weights = {
            'data': 0.3,
            'fixation': 0.3,
            'blink': 0.2,
            'saccade': 0.1,
            'trial': 0.1
        }
        
        overall_score = (
            data_quality['score'] * weights['data'] +
            fixation_quality['score'] * weights['fixation'] +
            blink_quality['score'] * weights['blink'] +
            saccade_quality['score'] * weights['saccade'] +
            trial_quality['score'] * weights['trial']
        )
        
        # Determine overall acceptability
        is_acceptable = (
            data_quality['is_acceptable'] and
            fixation_quality['is_acceptable'] and
            blink_quality['is_acceptable'] and
            saccade_quality['is_acceptable'] and
            trial_quality['is_acceptable']
        )
        
        overall_quality = {
            'score': overall_score,
            'is_acceptable': is_acceptable,
            'quality_level': self._get_quality_level(overall_score),
            'weights': weights
        }
        
        return overall_quality
    
    def _get_quality_level(self, score: float) -> str:
        """Get quality level based on score."""
        if score >= 0.9:
            return 'Excellent'
        elif score >= 0.8:
            return 'Good'
        elif score >= 0.7:
            return 'Acceptable'
        elif score >= 0.6:
            return 'Poor'
        else:
            return 'Unacceptable'
    
    def _get_quality_thresholds(self) -> Dict[str, float]:
        """Get quality control thresholds from config."""
        qc_config = self.config.get('quality_control', {})
        
        return {
            'min_fixation_percent': qc_config.get('min_fixation_percent', 0.7),
            'max_blink_rate': qc_config.get('max_blink_rate', 0.1),
            'min_trial_count': qc_config.get('min_trial_count', 50),
            'max_missing_data': qc_config.get('max_missing_data', 0.2),
            'min_data_quality': qc_config.get('min_data_quality', 0.8),
            'reference_angle': qc_config.get('reference_angle', 3.0)
        }
    
    def generate_quality_report(self, quality_results: Dict[str, Any],
                              subject_id: str = "Unknown") -> str:
        """Generate a human-readable quality report."""
        report = f"""
Quality Control Report for Subject: {subject_id}
================================================

Overall Quality Score: {quality_results['overall_quality']['score']:.2f} ({quality_results['overall_quality']['quality_level']})
Overall Acceptable: {'Yes' if quality_results['overall_quality']['is_acceptable'] else 'No'}

Data Quality:
- Missing Data: {quality_results['data_quality']['missing_percentage']:.1f}%
- Length Consistency: {quality_results['data_quality']['length_consistency']:.3f}
- Acceptable: {'Yes' if quality_results['data_quality']['is_acceptable'] else 'No'}

Fixation Quality:
- Fixation Percentage: {quality_results['fixation_quality']['fixation_percentage']:.1f}%
- Acceptable: {'Yes' if quality_results['fixation_quality']['is_acceptable'] else 'No'}

Blink Quality:
- Blink Percentage: {quality_results['blink_quality']['blink_percentage']:.1f}%
- Acceptable: {'Yes' if quality_results['blink_quality']['is_acceptable'] else 'No'}

Saccade Quality:
- Number of Saccades: {quality_results['saccade_quality']['n_saccades']}
- Saccade Rate: {quality_results['saccade_quality']['saccade_rate']:.2f} per trial
- Acceptable: {'Yes' if quality_results['saccade_quality']['is_acceptable'] else 'No'}

Trial Quality:
- Total Trials: {quality_results['trial_quality']['n_trials']}
- Acceptable Trials: {quality_results['trial_quality']['acceptable_trials']} ({quality_results['trial_quality']['acceptable_percentage']:.1f}%)
- Acceptable: {'Yes' if quality_results['trial_quality']['is_acceptable'] else 'No'}

Recommendations:
"""
        
        if not quality_results['overall_quality']['is_acceptable']:
            report += "- Data quality is below acceptable thresholds\n"
            report += "- Consider re-running the experiment or excluding this subject\n"
        else:
            report += "- Data quality is acceptable for analysis\n"
        
        return report
    
    def filter_trials_by_quality(self, trial_data: List[pd.DataFrame],
                               trial_info: pd.DataFrame,
                               quality_threshold: float = 0.7) -> Tuple[List[pd.DataFrame], pd.DataFrame]:
        """Filter trials based on quality threshold."""
        filtered_trials = []
        filtered_info = []
        
        for i, trial_df in enumerate(trial_data):
            # Calculate trial quality
            expected_length = 1750  # Default trial length
            actual_length = len(trial_df)
            length_quality = 1 - abs(actual_length - expected_length) / expected_length
            
            # Check data completeness
            if 'left_x' in trial_df.columns:
                gaze_data = trial_df[['left_x', 'left_y']].values
            else:
                gaze_data = trial_df[['right_x', 'right_y']].values
            
            completeness = 1 - np.sum(np.isnan(gaze_data)) / gaze_data.size
            
            # Overall trial quality
            trial_quality = (length_quality + completeness) / 2
            
            if trial_quality >= quality_threshold:
                filtered_trials.append(trial_df)
                filtered_info.append(trial_info.iloc[i])
        
        filtered_info_df = pd.DataFrame(filtered_info)
        
        self.logger.info(f"Filtered {len(trial_data) - len(filtered_trials)} trials below quality threshold")
        
        return filtered_trials, filtered_info_df 