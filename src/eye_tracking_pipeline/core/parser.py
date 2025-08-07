"""
Data parser for EyeLink ASCII files.
"""

import numpy as np
import pandas as pd
import time
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union
from scipy import stats

from ..utils.helpers import deg2pix, calculate_velocity, smooth_data, remove_outliers
from ..utils.config import Config

logger = logging.getLogger(__name__)


class DataParser:
    """
    Parser for EyeLink ASCII files and data processing.
    """
    
    def __init__(self, config: Config):
        """
        Initialize data parser.
        
        Args:
            config: Configuration object
        """
        self.config = config
        self.logger = logging.getLogger(__name__)
    
    def parse_eyelink_asc(self, asc_filename: Union[str, Path]) -> Dict[str, pd.DataFrame]:
        """
        Parse EyeLink ASCII file and extract data.
        
        Args:
            asc_filename: Path to ASCII file
            
        Returns:
            Dictionary containing parsed dataframes
        """
        asc_filename = Path(asc_filename)
        
        if not asc_filename.exists():
            raise FileNotFoundError(f"ASCII file not found: {asc_filename}")
        
        self.logger.info(f"Parsing ASCII file: {asc_filename}")
        
        # Initialize data structures
        samples = []
        messages = []
        fixations = []
        saccades = []
        blinks = []
        events = []
        
        try:
            with open(asc_filename, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    
                    if not line or line.startswith('**'):
                        continue
                    
                    # Parse different line types
                    if line.startswith('MSG'):
                        messages.append(self._parse_message(line, line_num))
                    elif line.startswith('EFIX'):
                        fixations.append(self._parse_fixation(line, line_num))
                    elif line.startswith('ESACC'):
                        saccades.append(self._parse_saccade(line, line_num))
                    elif line.startswith('EBLINK'):
                        blinks.append(self._parse_blink(line, line_num))
                    elif line.startswith('START') or line.startswith('END'):
                        events.append(self._parse_event(line, line_num))
                    else:
                        # Try to parse as sample data
                        sample = self._parse_sample(line, line_num)
                        if sample is not None:
                            samples.append(sample)
        
        except Exception as e:
            self.logger.error(f"Error parsing ASCII file {asc_filename}: {e}")
            raise
        
        # Convert to DataFrames
        dataframes = {}
        
        if samples:
            dataframes['samples'] = pd.DataFrame(samples)
        if messages:
            dataframes['messages'] = pd.DataFrame(messages)
        if fixations:
            dataframes['fixations'] = pd.DataFrame(fixations)
        if saccades:
            dataframes['saccades'] = pd.DataFrame(saccades)
        if blinks:
            dataframes['blinks'] = pd.DataFrame(blinks)
        if events:
            dataframes['events'] = pd.DataFrame(events)
        
        self.logger.info(f"Parsed {len(samples)} samples, {len(messages)} messages, "
                        f"{len(fixations)} fixations, {len(saccades)} saccades, "
                        f"{len(blinks)} blinks")
        
        return dataframes
    
    def _parse_sample(self, line: str, line_num: int) -> Optional[Dict[str, Any]]:
        """Parse sample line."""
        try:
            parts = line.split('\t')
            if len(parts) < 3:
                return None
            
            timestamp = float(parts[0])
            
            # Parse gaze data
            if len(parts) >= 5:
                left_x = float(parts[1]) if parts[1] != '.' else np.nan
                left_y = float(parts[2]) if parts[2] != '.' else np.nan
                right_x = float(parts[3]) if parts[3] != '.' else np.nan
                right_y = float(parts[4]) if parts[4] != '.' else np.nan
            else:
                left_x = left_y = right_x = right_y = np.nan
            
            # Parse pupil data
            if len(parts) >= 7:
                left_pupil = float(parts[5]) if parts[5] != '.' else np.nan
                right_pupil = float(parts[6]) if parts[6] != '.' else np.nan
            else:
                left_pupil = right_pupil = np.nan
            
            return {
                'timestamp': timestamp,
                'left_x': left_x,
                'left_y': left_y,
                'right_x': right_x,
                'right_y': right_y,
                'left_pupil': left_pupil,
                'right_pupil': right_pupil
            }
        
        except (ValueError, IndexError):
            return None
    
    def _parse_message(self, line: str, line_num: int) -> Dict[str, Any]:
        """Parse message line."""
        try:
            parts = line.split('\t')
            timestamp = float(parts[0].split()[1])
            message = parts[1] if len(parts) > 1 else ""
            
            return {
                'timestamp': timestamp,
                'message': message,
                'line_number': line_num
            }
        
        except (ValueError, IndexError):
            return {
                'timestamp': np.nan,
                'message': line,
                'line_number': line_num
            }
    
    def _parse_fixation(self, line: str, line_num: int) -> Dict[str, Any]:
        """Parse fixation line."""
        try:
            parts = line.split('\t')
            eye = parts[0].split()[1]
            start_time = float(parts[1])
            end_time = float(parts[2])
            duration = float(parts[3])
            start_x = float(parts[4])
            start_y = float(parts[5])
            end_x = float(parts[6])
            end_y = float(parts[7])
            pupil_size = float(parts[8]) if len(parts) > 8 else np.nan
            
            return {
                'eye': eye,
                'start_time': start_time,
                'end_time': end_time,
                'duration': duration,
                'start_x': start_x,
                'start_y': start_y,
                'end_x': end_x,
                'end_y': end_y,
                'pupil_size': pupil_size,
                'line_number': line_num
            }
        
        except (ValueError, IndexError):
            return {
                'eye': 'unknown',
                'start_time': np.nan,
                'end_time': np.nan,
                'duration': np.nan,
                'start_x': np.nan,
                'start_y': np.nan,
                'end_x': np.nan,
                'end_y': np.nan,
                'pupil_size': np.nan,
                'line_number': line_num
            }
    
    def _parse_saccade(self, line: str, line_num: int) -> Dict[str, Any]:
        """Parse saccade line."""
        try:
            parts = line.split('\t')
            eye = parts[0].split()[1]
            start_time = float(parts[1])
            end_time = float(parts[2])
            duration = float(parts[3])
            start_x = float(parts[4])
            start_y = float(parts[5])
            end_x = float(parts[6])
            end_y = float(parts[7])
            amplitude = float(parts[8])
            peak_velocity = float(parts[9])
            
            return {
                'eye': eye,
                'start_time': start_time,
                'end_time': end_time,
                'duration': duration,
                'start_x': start_x,
                'start_y': start_y,
                'end_x': end_x,
                'end_y': end_y,
                'amplitude': amplitude,
                'peak_velocity': peak_velocity,
                'line_number': line_num
            }
        
        except (ValueError, IndexError):
            return {
                'eye': 'unknown',
                'start_time': np.nan,
                'end_time': np.nan,
                'duration': np.nan,
                'start_x': np.nan,
                'start_y': np.nan,
                'end_x': np.nan,
                'end_y': np.nan,
                'amplitude': np.nan,
                'peak_velocity': np.nan,
                'line_number': line_num
            }
    
    def _parse_blink(self, line: str, line_num: int) -> Dict[str, Any]:
        """Parse blink line."""
        try:
            parts = line.split('\t')
            eye = parts[0].split()[1]
            start_time = float(parts[1])
            end_time = float(parts[2])
            duration = float(parts[3])
            
            return {
                'eye': eye,
                'start_time': start_time,
                'end_time': end_time,
                'duration': duration,
                'line_number': line_num
            }
        
        except (ValueError, IndexError):
            return {
                'eye': 'unknown',
                'start_time': np.nan,
                'end_time': np.nan,
                'duration': np.nan,
                'line_number': line_num
            }
    
    def _parse_event(self, line: str, line_num: int) -> Dict[str, Any]:
        """Parse event line."""
        try:
            parts = line.split('\t')
            event_type = parts[0].split()[0]
            timestamp = float(parts[0].split()[1])
            
            return {
                'event_type': event_type,
                'timestamp': timestamp,
                'line_number': line_num
            }
        
        except (ValueError, IndexError):
            return {
                'event_type': 'unknown',
                'timestamp': np.nan,
                'line_number': line_num
            }
    
    def extract_timestamps(self, messages_df: pd.DataFrame, 
                         triggers: Dict[str, Any]) -> Dict[str, np.ndarray]:
        """
        Extract timestamps for different event types.
        
        Args:
            messages_df: DataFrame with message data
            triggers: Dictionary with trigger definitions
            
        Returns:
            Dictionary with timestamps for each event type
        """
        timestamps = {}
        
        for event_type, trigger_ids in triggers.items():
            if isinstance(trigger_ids, list):
                # Range of trigger IDs
                start_id, end_id = trigger_ids
                mask = messages_df['message'].str.contains(
                    f'TRIALID\\s+({start_id}|{end_id}|[0-9]+)', 
                    regex=True, na=False
                )
            else:
                # Single trigger ID
                mask = messages_df['message'].str.contains(
                    f'TRIALID\\s+{trigger_ids}', 
                    regex=True, na=False
                )
            
            timestamps[event_type] = messages_df.loc[mask, 'timestamp'].values
        
        return timestamps
    
    def sequence_eye_data(self, samples_df: pd.DataFrame, 
                         timestamps: Dict[str, np.ndarray],
                         params: Dict[str, Any]) -> Tuple[List[pd.DataFrame], pd.DataFrame]:
        """
        Sequence eye data into trials.
        
        Args:
            samples_df: DataFrame with sample data
            timestamps: Dictionary with event timestamps
            params: Analysis parameters
            
        Returns:
            Tuple of (trial_data, trial_info)
        """
        trial_data = []
        trial_info = []
        
        fs = params['sampling_frequency']
        pre_stim = params['pre_stim']
        post_stim = params['post_stim']
        trial_time_points = params['trial_time_points']
        
        # Get trial timestamps
        trial_timestamps = timestamps.get('trial_onset', [])
        
        for i, trial_start in enumerate(trial_timestamps):
            # Calculate trial window
            start_time = trial_start - (pre_stim * 1000)  # Convert to ms
            end_time = trial_start + (post_stim * 1000)
            
            # Extract trial data
            trial_mask = (samples_df['timestamp'] >= start_time) & \
                        (samples_df['timestamp'] <= end_time)
            
            trial_samples = samples_df[trial_mask].copy()
            
            if len(trial_samples) == 0:
                self.logger.warning(f"No data found for trial {i}")
                continue
            
            # Resample to fixed time points if necessary
            if len(trial_samples) != trial_time_points:
                trial_samples = self._resample_trial_data(trial_samples, trial_time_points)
            
            trial_data.append(trial_samples)
            
            # Create trial info
            trial_info.append({
                'trial_id': i,
                'start_time': trial_start,
                'duration': post_stim + pre_stim,
                'n_samples': len(trial_samples)
            })
        
        trial_info_df = pd.DataFrame(trial_info)
        
        return trial_data, trial_info_df
    
    def _resample_trial_data(self, trial_samples: pd.DataFrame, 
                           target_points: int) -> pd.DataFrame:
        """Resample trial data to fixed number of points."""
        from scipy.interpolate import interp1d
        
        # Create time array
        time_orig = np.linspace(0, 1, len(trial_samples))
        time_new = np.linspace(0, 1, target_points)
        
        resampled_data = {}
        
        for col in trial_samples.columns:
            if col == 'timestamp':
                # Interpolate timestamps
                f_interp = interp1d(time_orig, trial_samples[col], 
                                  kind='linear', bounds_error=False, 
                                  fill_value='extrapolate')
                resampled_data[col] = f_interp(time_new)
            else:
                # Interpolate other data
                valid_mask = ~np.isnan(trial_samples[col])
                if valid_mask.sum() > 1:
                    f_interp = interp1d(time_orig[valid_mask], 
                                      trial_samples.loc[valid_mask, col],
                                      kind='linear', bounds_error=False, 
                                      fill_value='extrapolate')
                    resampled_data[col] = f_interp(time_new)
                else:
                    resampled_data[col] = np.full(target_points, np.nan)
        
        return pd.DataFrame(resampled_data)
    
    def remove_blinks(self, trial_data: List[pd.DataFrame], 
                     blinks_df: pd.DataFrame,
                     params: Dict[str, Any]) -> List[pd.DataFrame]:
        """
        Remove blink periods from trial data.
        
        Args:
            trial_data: List of trial DataFrames
            blinks_df: DataFrame with blink information
            params: Analysis parameters
            
        Returns:
            List of trial DataFrames with blinks removed
        """
        cleaned_trials = []
        
        for trial_df in trial_data:
            cleaned_trial = trial_df.copy()
            
            # Find blinks that overlap with this trial
            trial_start = trial_df['timestamp'].min()
            trial_end = trial_df['timestamp'].max()
            
            overlapping_blinks = blinks_df[
                (blinks_df['start_time'] <= trial_end) & 
                (blinks_df['end_time'] >= trial_start)
            ]
            
            # Mark blink periods as NaN
            for _, blink in overlapping_blinks.iterrows():
                blink_mask = (trial_df['timestamp'] >= blink['start_time']) & \
                           (trial_df['timestamp'] <= blink['end_time'])
                
                # Mark gaze and pupil data as NaN during blinks
                for col in ['left_x', 'left_y', 'right_x', 'right_y', 
                           'left_pupil', 'right_pupil']:
                    if col in cleaned_trial.columns:
                        cleaned_trial.loc[blink_mask, col] = np.nan
            
            cleaned_trials.append(cleaned_trial)
        
        return cleaned_trials
    
    def extract_saccades(self, trial_data: List[pd.DataFrame], 
                        params: Dict[str, Any]) -> Tuple[List[Dict], List[pd.DataFrame]]:
        """
        Extract saccades from trial data.
        
        Args:
            trial_data: List of trial DataFrames
            params: Analysis parameters
            
        Returns:
            Tuple of (saccade_info, cleaned_trial_data)
        """
        saccade_info = []
        cleaned_trials = []
        
        velocity_threshold = params['saccade']['velocity_threshold']
        min_duration = params['saccade']['min_duration']
        max_duration = params['saccade']['max_duration']
        fs = params['sampling_frequency']
        
        for trial_idx, trial_df in enumerate(trial_data):
            # Calculate velocity
            if 'left_x' in trial_df.columns and not trial_df['left_x'].isna().all():
                gaze_x = trial_df['left_x'].values
                gaze_y = trial_df['left_y'].values
            else:
                gaze_x = trial_df['right_x'].values
                gaze_y = trial_df['right_y'].values
            
            velocity = calculate_velocity(gaze_x, gaze_y, fs)
            
            # Detect saccades
            saccade_mask = velocity > velocity_threshold
            
            # Find saccade boundaries
            saccade_starts = []
            saccade_ends = []
            
            in_saccade = False
            for i, is_saccade in enumerate(saccade_mask):
                if is_saccade and not in_saccade:
                    saccade_starts.append(i)
                    in_saccade = True
                elif not is_saccade and in_saccade:
                    saccade_ends.append(i)
                    in_saccade = False
            
            # Process saccades
            cleaned_trial = trial_df.copy()
            
            for start, end in zip(saccade_starts, saccade_ends):
                duration = (end - start) / fs
                
                if min_duration <= duration <= max_duration:
                    # Valid saccade
                    saccade_info.append({
                        'trial_id': trial_idx,
                        'start_time': trial_df.iloc[start]['timestamp'],
                        'end_time': trial_df.iloc[end]['timestamp'],
                        'duration': duration,
                        'start_x': gaze_x[start],
                        'start_y': gaze_y[start],
                        'end_x': gaze_x[end],
                        'end_y': gaze_y[end],
                        'amplitude': np.sqrt((gaze_x[end] - gaze_x[start])**2 + 
                                           (gaze_y[end] - gaze_y[start])**2),
                        'peak_velocity': np.max(velocity[start:end])
                    })
                    
                    # Mark saccade period as NaN
                    for col in ['left_x', 'left_y', 'right_x', 'right_y']:
                        if col in cleaned_trial.columns:
                            cleaned_trial.loc[start:end, col] = np.nan
            
            cleaned_trials.append(cleaned_trial)
        
        return saccade_info, cleaned_trials
    
    def process_data(self, asc_filename: Union[str, Path], 
                    modality: str = "MEG") -> Dict[str, Any]:
        """
        Complete data processing pipeline.
        
        Args:
            asc_filename: Path to ASCII file
            modality: Data modality ('MEG', 'fMRI', 'ECoG')
            
        Returns:
            Dictionary with processed data
        """
        self.logger.info(f"Processing data from {asc_filename}")
        
        # Parse ASCII file
        dataframes = self.parse_eyelink_asc(asc_filename)
        
        # Get analysis parameters
        analysis_params = self.config.get_analysis_params(modality)
        
        # Extract timestamps
        triggers = {
            'trial_onset': [111, 148],  # Trial trigger IDs
            'stimulus': [1, 80]         # Stimulus trigger IDs
        }
        
        timestamps = self.extract_timestamps(dataframes['messages'], triggers)
        
        # Sequence data into trials
        trial_data, trial_info = self.sequence_eye_data(
            dataframes['samples'], timestamps, analysis_params
        )
        
        # Remove blinks
        if 'blinks' in dataframes:
            trial_data = self.remove_blinks(trial_data, dataframes['blinks'], analysis_params)
        
        # Extract saccades
        saccade_info, trial_data = self.extract_saccades(trial_data, analysis_params)
        
        # Create results dictionary
        results = {
            'trial_data': trial_data,
            'trial_info': trial_info,
            'saccade_info': saccade_info,
            'raw_dataframes': dataframes,
            'timestamps': timestamps,
            'analysis_params': analysis_params
        }
        
        self.logger.info(f"Processed {len(trial_data)} trials with {len(saccade_info)} saccades")
        
        return results 