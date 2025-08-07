"""
Analyzer for eye-tracking data.
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Tuple, Optional, Any, Union
from scipy import stats
from scipy.signal import find_peaks

from ..utils.helpers import (
    deg2pix, pix2deg, calc_fixation_density, calculate_distance_from_center,
    baseline_normalize, segment_data_by_condition, calculate_velocity,
    smooth_data, remove_outliers, calculate_statistics
)
from ..utils.config import Config

logger = logging.getLogger(__name__)


class Analyzer:
    """
    Analyzer for eye-tracking data.
    
    Performs fixation, saccade, and pupil analysis.
    """
    
    def __init__(self, config: Config):
        """
        Initialize analyzer.
        
        Args:
            config: Configuration object
        """
        self.config = config
        self.logger = logging.getLogger(__name__)
    
    def analyze_data(self, processed_data: Dict[str, Any], 
                    modality: str = "MEG") -> Dict[str, Any]:
        """
        Perform comprehensive analysis on processed data.
        
        Args:
            processed_data: Dictionary containing processed data
            modality: Data modality
            
        Returns:
            Dictionary containing analysis results
        """
        self.logger.info("Starting data analysis")
        
        # Extract data
        trial_data = processed_data['trial_data']
        trial_info = processed_data['trial_info']
        saccade_info = processed_data['saccade_info']
        analysis_params = processed_data['analysis_params']
        
        # Perform analyses
        fixation_results = self.analyze_fixations(trial_data, trial_info, analysis_params)
        saccade_results = self.analyze_saccades(saccade_info, trial_info, analysis_params)
        pupil_results = self.analyze_pupil(trial_data, trial_info, analysis_params)
        gaze_results = self.analyze_gaze(trial_data, trial_info, analysis_params)
        
        # Compile results
        analysis_results = {
            'fixation_analysis': fixation_results,
            'saccade_analysis': saccade_results,
            'pupil_analysis': pupil_results,
            'gaze_analysis': gaze_results,
            'analysis_params': analysis_params,
            'modality': modality
        }
        
        self.logger.info("Analysis completed")
        return analysis_results
    
    def analyze_fixations(self, trial_data: List[pd.DataFrame], 
                         trial_info: pd.DataFrame,
                         params: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyze fixation patterns.
        
        Args:
            trial_data: List of trial DataFrames
            trial_info: Trial information DataFrame
            params: Analysis parameters
            
        Returns:
            Dictionary containing fixation analysis results
        """
        self.logger.info("Analyzing fixations")
        
        # Extract gaze data
        gaze_x_all = []
        gaze_y_all = []
        
        for trial_df in trial_data:
            if 'left_x' in trial_df.columns and not trial_df['left_x'].isna().all():
                gaze_x_all.append(trial_df['left_x'].values)
                gaze_y_all.append(trial_df['left_y'].values)
            else:
                gaze_x_all.append(trial_df['right_x'].values)
                gaze_y_all.append(trial_df['right_y'].values)
        
        # Calculate fixation metrics
        fixation_metrics = self._calculate_fixation_metrics(gaze_x_all, gaze_y_all, params)
        
        # Calculate fixation density
        screen_dims = params.get('screen_resolution', [1920, 1080])
        fixation_density = calc_fixation_density(
            (np.concatenate(gaze_x_all), np.concatenate(gaze_y_all)),
            scale=20,  # 20 pixel bins
            screen_dims=screen_dims
        )
        
        # Analyze by condition
        condition_analysis = self._analyze_fixations_by_condition(
            trial_data, trial_info, params
        )
        
        results = {
            'fixation_metrics': fixation_metrics,
            'fixation_density': fixation_density,
            'condition_analysis': condition_analysis,
            'n_trials': len(trial_data)
        }
        
        return results
    
    def _calculate_fixation_metrics(self, gaze_x_all: List[np.ndarray],
                                  gaze_y_all: List[np.ndarray],
                                  params: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate fixation-related metrics."""
        # Calculate distance from center
        center = params.get('screen_center', [960, 540])
        distances = []
        
        for gaze_x, gaze_y in zip(gaze_x_all, gaze_y_all):
            trial_distances = calculate_distance_from_center(gaze_x, gaze_y, center)
            distances.extend(trial_distances[~np.isnan(trial_distances)])
        
        # Calculate metrics
        fixation_window = params.get('fixation_window', 3.0)
        fixation_window_pixels = deg2pix(
            params.get('viewing_distance', 100),
            fixation_window,
            params.get('cm_per_pixel', [0.03, 0.03])
        )
        
        metrics = {
            'mean_distance_from_center': np.mean(distances),
            'std_distance_from_center': np.std(distances),
            'median_distance_from_center': np.median(distances),
            'percent_within_fixation_window': np.mean(np.array(distances) <= fixation_window_pixels),
            'total_gaze_points': len(distances),
            'fixation_window_pixels': fixation_window_pixels
        }
        
        return metrics
    
    def _analyze_fixations_by_condition(self, trial_data: List[pd.DataFrame],
                                      trial_info: pd.DataFrame,
                                      params: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze fixations by experimental condition."""
        # This would need to be implemented based on your specific experimental design
        # For now, return empty dict
        return {}
    
    def analyze_saccades(self, saccade_info: List[Dict], 
                        trial_info: pd.DataFrame,
                        params: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyze saccade patterns.
        
        Args:
            saccade_info: List of saccade dictionaries
            trial_info: Trial information DataFrame
            params: Analysis parameters
            
        Returns:
            Dictionary containing saccade analysis results
        """
        self.logger.info("Analyzing saccades")
        
        if not saccade_info:
            return {'n_saccades': 0, 'saccade_metrics': {}}
        
        # Convert to DataFrame
        saccade_df = pd.DataFrame(saccade_info)
        
        # Calculate saccade metrics
        metrics = {
            'n_saccades': len(saccade_df),
            'mean_duration': saccade_df['duration'].mean(),
            'std_duration': saccade_df['duration'].std(),
            'mean_amplitude': saccade_df['amplitude'].mean(),
            'std_amplitude': saccade_df['amplitude'].std(),
            'mean_peak_velocity': saccade_df['peak_velocity'].mean(),
            'std_peak_velocity': saccade_df['peak_velocity'].std(),
            'saccade_rate': len(saccade_df) / len(trial_info)  # saccades per trial
        }
        
        # Analyze saccade directions
        directions = self._calculate_saccade_directions(saccade_df)
        
        # Analyze by trial
        trial_analysis = self._analyze_saccades_by_trial(saccade_df, trial_info)
        
        results = {
            'saccade_metrics': metrics,
            'saccade_directions': directions,
            'trial_analysis': trial_analysis,
            'saccade_data': saccade_df
        }
        
        return results
    
    def _calculate_saccade_directions(self, saccade_df: pd.DataFrame) -> Dict[str, Any]:
        """Calculate saccade direction statistics."""
        # Calculate horizontal and vertical components
        dx = saccade_df['end_x'] - saccade_df['start_x']
        dy = saccade_df['end_y'] - saccade_df['start_y']
        
        # Calculate angles
        angles = np.arctan2(dy, dx) * 180 / np.pi
        
        # Categorize directions
        directions = {
            'right': np.sum((angles >= -45) & (angles <= 45)),
            'left': np.sum((angles >= 135) | (angles <= -135)),
            'up': np.sum((angles >= 45) & (angles <= 135)),
            'down': np.sum((angles >= -135) & (angles <= -45))
        }
        
        return {
            'direction_counts': directions,
            'mean_angle': np.mean(angles),
            'std_angle': np.std(angles),
            'angles': angles.tolist()
        }
    
    def _analyze_saccades_by_trial(self, saccade_df: pd.DataFrame,
                                 trial_info: pd.DataFrame) -> Dict[str, Any]:
        """Analyze saccades by trial."""
        trial_analysis = {}
        
        for trial_id in trial_info['trial_id']:
            trial_saccades = saccade_df[saccade_df['trial_id'] == trial_id]
            
            trial_analysis[trial_id] = {
                'n_saccades': len(trial_saccades),
                'mean_duration': trial_saccades['duration'].mean() if len(trial_saccades) > 0 else 0,
                'mean_amplitude': trial_saccades['amplitude'].mean() if len(trial_saccades) > 0 else 0
            }
        
        return trial_analysis
    
    def analyze_pupil(self, trial_data: List[pd.DataFrame], 
                     trial_info: pd.DataFrame,
                     params: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyze pupil size data.
        
        Args:
            trial_data: List of trial DataFrames
            trial_info: Trial information DataFrame
            params: Analysis parameters
            
        Returns:
            Dictionary containing pupil analysis results
        """
        self.logger.info("Analyzing pupil data")
        
        # Extract pupil data
        pupil_data = []
        valid_trials = []
        
        for i, trial_df in enumerate(trial_data):
            if 'left_pupil' in trial_df.columns and not trial_df['left_pupil'].isna().all():
                pupil_data.append(trial_df['left_pupil'].values)
                valid_trials.append(i)
            elif 'right_pupil' in trial_df.columns and not trial_df['right_pupil'].isna().all():
                pupil_data.append(trial_df['right_pupil'].values)
                valid_trials.append(i)
        
        if not pupil_data:
            return {'n_trials': 0, 'pupil_metrics': {}}
        
        # Convert to DataFrame
        pupil_df = pd.DataFrame(pupil_data)
        
        # Baseline normalization
        baseline_window = (0, int(0.5 * params['sampling_frequency']))  # First 500ms
        pupil_df_normalized = baseline_normalize(pupil_df, baseline_window, axis=1)
        
        # Calculate pupil metrics
        metrics = self._calculate_pupil_metrics(pupil_df_normalized, params)
        
        # Analyze pupil response over time
        time_analysis = self._analyze_pupil_timecourse(pupil_df_normalized, params)
        
        # Analyze by condition
        condition_analysis = self._analyze_pupil_by_condition(
            pupil_df_normalized, trial_info.iloc[valid_trials], params
        )
        
        results = {
            'pupil_metrics': metrics,
            'time_analysis': time_analysis,
            'condition_analysis': condition_analysis,
            'n_trials': len(pupil_data),
            'pupil_data': pupil_df_normalized
        }
        
        return results
    
    def _calculate_pupil_metrics(self, pupil_df: pd.DataFrame,
                               params: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate pupil size metrics."""
        # Calculate statistics across trials
        mean_pupil = pupil_df.mean(axis=0)
        std_pupil = pupil_df.std(axis=0)
        
        # Find peak response
        peak_time_idx = np.argmax(mean_pupil)
        peak_time = peak_time_idx / params['sampling_frequency']
        
        # Calculate baseline and response
        baseline_period = int(0.5 * params['sampling_frequency'])
        response_period = slice(baseline_period, None)
        
        baseline_mean = np.mean(mean_pupil[:baseline_period])
        response_mean = np.mean(mean_pupil[response_period])
        response_amplitude = response_mean - baseline_mean
        
        metrics = {
            'baseline_mean': baseline_mean,
            'response_mean': response_mean,
            'response_amplitude': response_amplitude,
            'peak_time': peak_time,
            'peak_amplitude': mean_pupil[peak_time_idx],
            'mean_std': np.mean(std_pupil),
            'trial_variability': pupil_df.std(axis=1).mean()
        }
        
        return metrics
    
    def _analyze_pupil_timecourse(self, pupil_df: pd.DataFrame,
                                params: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze pupil response over time."""
        time_points = np.arange(pupil_df.shape[1]) / params['sampling_frequency']
        
        # Calculate mean and SEM across trials
        mean_response = pupil_df.mean(axis=0)
        sem_response = pupil_df.std(axis=0) / np.sqrt(pupil_df.shape[0])
        
        # Find significant time points (if baseline is available)
        baseline_period = int(0.5 * params['sampling_frequency'])
        baseline_mean = np.mean(mean_response[:baseline_period])
        baseline_std = np.std(mean_response[:baseline_period])
        
        # Simple significance test (z-score > 2)
        significant_mask = np.abs(mean_response - baseline_mean) > 2 * baseline_std
        
        time_analysis = {
            'time_points': time_points.tolist(),
            'mean_response': mean_response.tolist(),
            'sem_response': sem_response.tolist(),
            'significant_time_points': np.where(significant_mask)[0].tolist(),
            'baseline_mean': baseline_mean,
            'baseline_std': baseline_std
        }
        
        return time_analysis
    
    def _analyze_pupil_by_condition(self, pupil_df: pd.DataFrame,
                                  trial_info: pd.DataFrame,
                                  params: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze pupil responses by experimental condition."""
        # This would need to be implemented based on your specific experimental design
        # For now, return empty dict
        return {}
    
    def analyze_gaze(self, trial_data: List[pd.DataFrame], 
                    trial_info: pd.DataFrame,
                    params: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyze gaze patterns.
        
        Args:
            trial_data: List of trial DataFrames
            trial_info: Trial information DataFrame
            params: Analysis parameters
            
        Returns:
            Dictionary containing gaze analysis results
        """
        self.logger.info("Analyzing gaze patterns")
        
        # Extract gaze data
        gaze_x_all = []
        gaze_y_all = []
        
        for trial_df in trial_data:
            if 'left_x' in trial_df.columns and not trial_df['left_x'].isna().all():
                gaze_x_all.append(trial_df['left_x'].values)
                gaze_y_all.append(trial_df['left_y'].values)
            else:
                gaze_x_all.append(trial_df['right_x'].values)
                gaze_y_all.append(trial_df['right_y'].values)
        
        # Calculate gaze metrics
        gaze_metrics = self._calculate_gaze_metrics(gaze_x_all, gaze_y_all, params)
        
        # Calculate scan path length
        scan_paths = self._calculate_scan_paths(gaze_x_all, gaze_y_all)
        
        # Analyze gaze velocity
        velocity_analysis = self._analyze_gaze_velocity(gaze_x_all, gaze_y_all, params)
        
        # Analyze by condition
        condition_analysis = self._analyze_gaze_by_condition(
            trial_data, trial_info, params
        )
        
        results = {
            'gaze_metrics': gaze_metrics,
            'scan_paths': scan_paths,
            'velocity_analysis': velocity_analysis,
            'condition_analysis': condition_analysis,
            'n_trials': len(trial_data)
        }
        
        return results
    
    def _calculate_gaze_metrics(self, gaze_x_all: List[np.ndarray],
                              gaze_y_all: List[np.ndarray],
                              params: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate gaze-related metrics."""
        # Calculate total distance traveled
        total_distance = 0
        n_points = 0
        
        for gaze_x, gaze_y in zip(gaze_x_all, gaze_y_all):
            # Remove NaN values
            valid_mask = ~(np.isnan(gaze_x) | np.isnan(gaze_y))
            if np.sum(valid_mask) > 1:
                dx = np.diff(gaze_x[valid_mask])
                dy = np.diff(gaze_y[valid_mask])
                distance = np.sqrt(dx**2 + dy**2)
                total_distance += np.sum(distance)
                n_points += len(distance)
        
        # Calculate average velocity
        total_time = n_points / params['sampling_frequency']
        avg_velocity = total_distance / total_time if total_time > 0 else 0
        
        # Calculate spatial dispersion
        all_x = np.concatenate([x[~np.isnan(x)] for x in gaze_x_all])
        all_y = np.concatenate([y[~np.isnan(y)] for y in gaze_y_all])
        
        spatial_dispersion = np.sqrt(np.var(all_x) + np.var(all_y))
        
        metrics = {
            'total_distance': total_distance,
            'average_velocity': avg_velocity,
            'spatial_dispersion': spatial_dispersion,
            'total_gaze_points': n_points,
            'total_time': total_time
        }
        
        return metrics
    
    def _calculate_scan_paths(self, gaze_x_all: List[np.ndarray],
                            gaze_y_all: List[np.ndarray]) -> Dict[str, Any]:
        """Calculate scan path metrics."""
        scan_path_lengths = []
        
        for gaze_x, gaze_y in zip(gaze_x_all, gaze_y_all):
            # Remove NaN values
            valid_mask = ~(np.isnan(gaze_x) | np.isnan(gaze_y))
            if np.sum(valid_mask) > 1:
                dx = np.diff(gaze_x[valid_mask])
                dy = np.diff(gaze_y[valid_mask])
                path_length = np.sum(np.sqrt(dx**2 + dy**2))
                scan_path_lengths.append(path_length)
        
        return {
            'mean_scan_path_length': np.mean(scan_path_lengths),
            'std_scan_path_length': np.std(scan_path_lengths),
            'scan_path_lengths': scan_path_lengths
        }
    
    def _analyze_gaze_velocity(self, gaze_x_all: List[np.ndarray],
                             gaze_y_all: List[np.ndarray],
                             params: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze gaze velocity patterns."""
        all_velocities = []
        
        for gaze_x, gaze_y in zip(gaze_x_all, gaze_y_all):
            # Remove NaN values
            valid_mask = ~(np.isnan(gaze_x) | np.isnan(gaze_y))
            if np.sum(valid_mask) > 1:
                velocity = calculate_velocity(
                    gaze_x[valid_mask], gaze_y[valid_mask], params['sampling_frequency']
                )
                all_velocities.extend(velocity)
        
        if not all_velocities:
            return {'mean_velocity': 0, 'std_velocity': 0}
        
        return {
            'mean_velocity': np.mean(all_velocities),
            'std_velocity': np.std(all_velocities),
            'max_velocity': np.max(all_velocities),
            'velocity_distribution': np.histogram(all_velocities, bins=50)
        }
    
    def _analyze_gaze_by_condition(self, trial_data: List[pd.DataFrame],
                                 trial_info: pd.DataFrame,
                                 params: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze gaze patterns by experimental condition."""
        # This would need to be implemented based on your specific experimental design
        # For now, return empty dict
        return {} 