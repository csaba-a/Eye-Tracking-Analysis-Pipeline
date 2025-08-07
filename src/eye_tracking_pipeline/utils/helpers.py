"""
Helper functions for eye-tracking analysis.
"""

import numpy as np
import math
import pandas as pd
from typing import Tuple, List, Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


def deg2pix(view_distance: float, degrees: float, cm_per_pixel: np.ndarray) -> int:
    """
    Convert degrees to pixels.
    
    Args:
        view_distance: Viewer distance from the display screen (cm)
        degrees: Degrees visual angle to be converted to pixels
        cm_per_pixel: Size of one pixel in centimeters [width, height]
        
    Returns:
        Number of pixels corresponding to the degrees visual angle
    """
    # Calculate the size of the visual field
    centimeters = math.tan(math.radians(degrees) / 2) * (2 * view_distance)
    
    # Convert centimeters to pixels
    pixels = round(centimeters / cm_per_pixel[0])
    
    return pixels


def pix2deg(pixels: int, view_distance: float, cm_per_pixel: np.ndarray) -> float:
    """
    Convert pixels to degrees.
    
    Args:
        pixels: Number of pixels to convert
        view_distance: Viewer distance from the display screen (cm)
        cm_per_pixel: Size of one pixel in centimeters [width, height]
        
    Returns:
        Degrees visual angle corresponding to the pixels
    """
    # Convert pixels to centimeters
    centimeters = pixels * cm_per_pixel[0]
    
    # Convert to degrees
    degrees = 2 * math.degrees(math.atan(centimeters / (2 * view_distance)))
    
    return degrees


def calc_fixation_density(gaze: Tuple[np.ndarray, np.ndarray], 
                         scale: float, 
                         screen_dims: Tuple[int, int]) -> np.ndarray:
    """
    Calculate fixation density by dividing screen into bins and summing gaze time.
    
    Args:
        gaze: Tuple of (gazeX, gazeY) arrays where each is NxD matrix
              (N trials, D timepoints)
        scale: Size of each bin in pixels
        screen_dims: Screen dimensions (width, height) in pixels
        
    Returns:
        Fixation density matrix
    """
    # Ensure inputs are arrays
    gaze_x = np.array(gaze[0]).flatten()
    gaze_y = np.array(gaze[1]).flatten()
    
    # Initialize fixation density matrix
    n_rows = int(np.ceil(screen_dims[1] / scale))
    n_cols = int(np.ceil(screen_dims[0] / scale))
    fix_density = np.zeros((n_rows, n_cols))
    
    # Calculate density for each bin
    for i in range(n_cols):
        for j in range(n_rows):
            x_mask = (gaze_x >= scale * i) & (gaze_x <= scale * (i + 1))
            y_mask = (gaze_y >= scale * j) & (gaze_y <= scale * (j + 1))
            fix_density[j, i] = np.sum(x_mask & y_mask) / len(gaze_x)
    
    return fix_density


def calculate_distance_from_center(gaze_x: np.ndarray, 
                                 gaze_y: np.ndarray, 
                                 center: Tuple[float, float]) -> np.ndarray:
    """
    Calculate distance from fixation center for gaze data.
    
    Args:
        gaze_x: X-coordinates of gaze points
        gaze_y: Y-coordinates of gaze points
        center: Center point (x, y) in pixels
        
    Returns:
        Distance from center for each gaze point
    """
    return np.sqrt((gaze_x - center[0]) ** 2 + (gaze_y - center[1]) ** 2)


def baseline_normalize(data: pd.DataFrame, 
                      baseline_window: Tuple[int, int], 
                      axis: int = 1) -> pd.DataFrame:
    """
    Baseline normalize data by subtracting mean of baseline period.
    
    Args:
        data: Data to normalize (DataFrame)
        baseline_window: (start, end) indices for baseline period
        axis: Axis along which to normalize (0=rows, 1=columns)
        
    Returns:
        Baseline-normalized data
    """
    normalized_data = pd.DataFrame()
    
    if axis == 1:  # Normalize across time (columns)
        for i in range(data.shape[0]):
            baseline_mean = np.nanmean(data.iloc[i, baseline_window[0]:baseline_window[1]])
            normalized_data.loc[i, :] = data.iloc[i, :] - baseline_mean
    else:  # Normalize across trials (rows)
        for j in range(data.shape[1]):
            baseline_mean = np.nanmean(data.iloc[baseline_window[0]:baseline_window[1], j])
            normalized_data.loc[:, j] = data.iloc[:, j] - baseline_mean
    
    return normalized_data


def segment_data_by_condition(data: pd.DataFrame, 
                            trial_info: pd.DataFrame, 
                            condition: str) -> Dict[str, pd.DataFrame]:
    """
    Segment data by experimental condition.
    
    Args:
        data: Data to segment (DataFrame)
        trial_info: Trial information with condition labels
        condition: Condition type ('Relevance', 'Category', 'Orientation', 'Duration')
        
    Returns:
        Dictionary with condition-segmented data
    """
    condition_mapping = {
        'Relevance': ['Target', 'NonTarget', 'Irrelevant'],
        'Category': ['Face', 'Object', 'Letter', 'False'],
        'Orientation': ['Center', 'Left', 'Right'],
        'Duration': ['Short', 'Medium', 'Long']
    }
    
    if condition not in condition_mapping:
        raise ValueError(f"Unknown condition: {condition}")
    
    segmented_data = {}
    
    for sub_condition in condition_mapping[condition]:
        mask = trial_info[condition] == sub_condition
        if mask.any():
            segmented_data[sub_condition] = data[mask]
    
    return segmented_data


def calculate_velocity(gaze_x: np.ndarray, 
                     gaze_y: np.ndarray, 
                     sampling_freq: float) -> np.ndarray:
    """
    Calculate gaze velocity from position data.
    
    Args:
        gaze_x: X-coordinates of gaze points
        gaze_y: Y-coordinates of gaze points
        sampling_freq: Sampling frequency in Hz
        
    Returns:
        Velocity array in pixels/second
    """
    # Calculate differences
    dx = np.diff(gaze_x)
    dy = np.diff(gaze_y)
    
    # Calculate velocity
    velocity = np.sqrt(dx**2 + dy**2) * sampling_freq
    
    # Pad with first velocity value
    velocity = np.concatenate([[velocity[0]], velocity])
    
    return velocity


def smooth_data(data: np.ndarray, 
               window_size: int = 5, 
               method: str = 'gaussian') -> np.ndarray:
    """
    Smooth data using specified method.
    
    Args:
        data: Data to smooth
        window_size: Size of smoothing window
        method: Smoothing method ('gaussian', 'uniform', 'median')
        
    Returns:
        Smoothed data
    """
    if method == 'gaussian':
        from scipy.ndimage import gaussian_filter1d
        return gaussian_filter1d(data, sigma=window_size/3)
    elif method == 'uniform':
        from scipy.ndimage import uniform_filter1d
        return uniform_filter1d(data, size=window_size)
    elif method == 'median':
        from scipy.ndimage import median_filter
        return median_filter(data, size=window_size)
    else:
        raise ValueError(f"Unknown smoothing method: {method}")


def remove_outliers(data: np.ndarray, 
                   method: str = 'iqr', 
                   threshold: float = 1.5) -> np.ndarray:
    """
    Remove outliers from data.
    
    Args:
        data: Data to clean
        method: Outlier detection method ('iqr', 'zscore', 'mad')
        threshold: Threshold for outlier detection
        
    Returns:
        Data with outliers replaced by NaN
    """
    data_clean = data.copy()
    
    if method == 'iqr':
        q1 = np.percentile(data, 25)
        q3 = np.percentile(data, 75)
        iqr = q3 - q1
        lower_bound = q1 - threshold * iqr
        upper_bound = q3 + threshold * iqr
        outlier_mask = (data < lower_bound) | (data > upper_bound)
    
    elif method == 'zscore':
        z_scores = np.abs((data - np.mean(data)) / np.std(data))
        outlier_mask = z_scores > threshold
    
    elif method == 'mad':
        median = np.median(data)
        mad = np.median(np.abs(data - median))
        z_scores = 0.6745 * (data - median) / mad
        outlier_mask = np.abs(z_scores) > threshold
    
    else:
        raise ValueError(f"Unknown outlier detection method: {method}")
    
    data_clean[outlier_mask] = np.nan
    return data_clean


def interpolate_missing_data(data: np.ndarray, 
                           method: str = 'linear') -> np.ndarray:
    """
    Interpolate missing data (NaN values).
    
    Args:
        data: Data with missing values
        method: Interpolation method ('linear', 'cubic', 'nearest')
        
    Returns:
        Data with interpolated values
    """
    from scipy.interpolate import interp1d
    
    # Find non-NaN indices
    valid_indices = ~np.isnan(data)
    
    if not valid_indices.any():
        logger.warning("No valid data points found for interpolation")
        return data
    
    if valid_indices.all():
        return data  # No missing data
    
    # Create interpolation function
    x_valid = np.where(valid_indices)[0]
    y_valid = data[valid_indices]
    
    if len(x_valid) < 2:
        logger.warning("Insufficient valid data points for interpolation")
        return data
    
    try:
        f_interp = interp1d(x_valid, y_valid, kind=method, 
                           bounds_error=False, fill_value='extrapolate')
        
        # Interpolate all points
        x_all = np.arange(len(data))
        data_interpolated = f_interp(x_all)
        
        return data_interpolated
    
    except Exception as e:
        logger.error(f"Interpolation failed: {e}")
        return data


def calculate_statistics(data: np.ndarray, 
                        axis: Optional[int] = None) -> Dict[str, float]:
    """
    Calculate descriptive statistics for data.
    
    Args:
        data: Data to analyze
        axis: Axis along which to calculate statistics (None for all data)
        
    Returns:
        Dictionary with statistics
    """
    stats = {
        'mean': np.nanmean(data, axis=axis),
        'std': np.nanstd(data, axis=axis),
        'median': np.nanmedian(data, axis=axis),
        'min': np.nanmin(data, axis=axis),
        'max': np.nanmax(data, axis=axis),
        'q25': np.nanpercentile(data, 25, axis=axis),
        'q75': np.nanpercentile(data, 75, axis=axis),
        'n_valid': np.sum(~np.isnan(data), axis=axis)
    }
    
    return stats


def validate_data_quality(data: np.ndarray, 
                         min_valid_ratio: float = 0.8) -> Dict[str, Any]:
    """
    Validate data quality and return quality metrics.
    
    Args:
        data: Data to validate
        min_valid_ratio: Minimum ratio of valid data points
        
    Returns:
        Dictionary with quality metrics
    """
    total_points = data.size
    valid_points = np.sum(~np.isnan(data))
    missing_points = total_points - valid_points
    
    quality_metrics = {
        'total_points': total_points,
        'valid_points': valid_points,
        'missing_points': missing_points,
        'valid_ratio': valid_points / total_points,
        'missing_ratio': missing_points / total_points,
        'is_acceptable': (valid_points / total_points) >= min_valid_ratio
    }
    
    return quality_metrics 