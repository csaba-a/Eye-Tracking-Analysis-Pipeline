"""
Plotting utilities for eye-tracking analysis.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import seaborn as sns
import pandas as pd
import os
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any, Union
import warnings

warnings.filterwarnings('ignore')

# Set default style
plt.style.use('seaborn-v0_8')


def setup_plotting_style(style: str = 'seaborn-v0_8', 
                        dpi: int = 300,
                        figsize: Tuple[int, int] = (12, 8)) -> None:
    """
    Setup plotting style and parameters.
    
    Args:
        style: Matplotlib style to use
        dpi: DPI for figures
        figsize: Default figure size
    """
    plt.style.use(style)
    plt.rcParams['figure.dpi'] = dpi
    plt.rcParams['figure.figsize'] = figsize
    plt.rcParams['savefig.dpi'] = dpi
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.titlesize'] = 12
    plt.rcParams['axes.labelsize'] = 10
    plt.rcParams['xtick.labelsize'] = 9
    plt.rcParams['ytick.labelsize'] = 9
    plt.rcParams['legend.fontsize'] = 9


def create_figure(n_subplots: Tuple[int, int] = (1, 1),
                 figsize: Optional[Tuple[int, int]] = None,
                 dpi: int = 300,
                 style: str = 'seaborn-v0_8') -> Tuple[plt.Figure, np.ndarray]:
    """
    Create a figure with appropriate properties for analysis results.
    
    Args:
        n_subplots: Number of subplots (rows, columns)
        figsize: Figure size (width, height) in inches
        dpi: DPI for the figure
        style: Matplotlib style
        
    Returns:
        Tuple of (figure, axes)
    """
    if figsize is None:
        figsize = (12, 8)
    
    setup_plotting_style(style, dpi, figsize)
    
    fig, axs = plt.subplots(n_subplots[0], n_subplots[1], 
                           figsize=figsize, dpi=dpi)
    
    # Ensure axs is always an array
    if n_subplots[0] == 1 and n_subplots[1] == 1:
        axs = np.array([axs])
    elif n_subplots[0] == 1 or n_subplots[1] == 1:
        axs = axs.reshape(-1)
    
    return fig, axs


def save_figure(fig: plt.Figure, 
               filename: str, 
               filepath: Union[str, Path],
               save_formats: List[str] = ['png', 'pdf'],
               dpi: int = 300) -> None:
    """
    Save figure in multiple formats.
    
    Args:
        fig: Figure to save
        filename: Name of the file (without extension)
        filepath: Directory to save the file
        save_formats: List of formats to save ('png', 'pdf', 'eps', 'svg')
        dpi: DPI for raster formats
    """
    filepath = Path(filepath)
    filepath.mkdir(parents=True, exist_ok=True)
    
    for fmt in save_formats:
        if fmt.lower() == 'png':
            fig.savefig(filepath / f"{filename}.png", 
                       dpi=dpi, format='png', bbox_inches='tight')
        elif fmt.lower() == 'pdf':
            fig.savefig(filepath / f"{filename}.pdf", 
                       format='pdf', bbox_inches='tight')
        elif fmt.lower() == 'eps':
            fig.savefig(filepath / f"{filename}.eps", 
                       dpi=dpi, format='eps', bbox_inches='tight')
        elif fmt.lower() == 'svg':
            fig.savefig(filepath / f"{filename}.svg", 
                       format='svg', bbox_inches='tight')


def plot_error_line(x: np.ndarray, 
                   y: np.ndarray, 
                   se: np.ndarray,
                   title: str = "",
                   xlabel: str = "",
                   ylabel: str = "",
                   conditions: Optional[List[str]] = None,
                   colors: Optional[List[str]] = None,
                   ax: Optional[plt.Axes] = None,
                   **kwargs) -> plt.Axes:
    """
    Plot line with error bands.
    
    Args:
        x: X-axis data
        y: Y-axis data (NxD array where N is conditions, D is timepoints)
        se: Standard errors (same shape as y)
        title: Figure title
        xlabel: X-axis label
        ylabel: Y-axis label
        conditions: List of condition names
        colors: List of colors for each condition
        ax: Axes to plot on (if None, creates new figure)
        **kwargs: Additional plotting arguments
        
    Returns:
        Axes object
    """
    if ax is None:
        fig, ax = create_figure()
    
    if colors is None:
        colors = plt.cm.Set1(np.linspace(0, 1, y.shape[0]))
    
    for i in range(y.shape[0]):
        condition_name = conditions[i] if conditions else f"Condition {i+1}"
        ax.plot(x, y[i], color=colors[i], label=condition_name, **kwargs)
        ax.fill_between(x, y[i] - se[i], y[i] + se[i], 
                       color=colors[i], alpha=0.3)
    
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    return ax


def plot_heatmap(data: np.ndarray,
                title: str = "",
                roi_size: Optional[Tuple[int, int]] = None,
                screen_dims: Optional[Tuple[int, int]] = None,
                colormap: str = 'viridis',
                ax: Optional[plt.Axes] = None,
                **kwargs) -> plt.Axes:
    """
    Plot heatmap of data.
    
    Args:
        data: 2D array to plot as heatmap
        title: Figure title
        roi_size: Size of regions of interest
        screen_dims: Screen dimensions for scaling
        colormap: Colormap to use
        ax: Axes to plot on (if None, creates new figure)
        **kwargs: Additional plotting arguments
        
    Returns:
        Axes object
    """
    if ax is None:
        fig, ax = create_figure()
    
    im = ax.imshow(data, cmap=colormap, aspect='auto', **kwargs)
    
    if roi_size is not None:
        # Add ROI rectangles
        for i in range(0, data.shape[1], roi_size[0]):
            for j in range(0, data.shape[0], roi_size[1]):
                rect = patches.Rectangle((i-0.5, j-0.5), roi_size[0], roi_size[1],
                                       linewidth=1, edgecolor='white', facecolor='none')
                ax.add_patch(rect)
    
    ax.set_title(title)
    plt.colorbar(im, ax=ax)
    
    return ax


def plot_gaze_heatmap(gaze_x: np.ndarray,
                     gaze_y: np.ndarray,
                     screen_dims: Tuple[int, int],
                     title: str = "Gaze Heatmap",
                     bins: int = 50,
                     colormap: str = 'hot',
                     ax: Optional[plt.Axes] = None) -> plt.Axes:
    """
    Plot heatmap of gaze data.
    
    Args:
        gaze_x: X-coordinates of gaze points
        gaze_y: Y-coordinates of gaze points
        screen_dims: Screen dimensions (width, height)
        title: Figure title
        bins: Number of bins for histogram
        colormap: Colormap to use
        ax: Axes to plot on (if None, creates new figure)
        
    Returns:
        Axes object
    """
    if ax is None:
        fig, ax = create_figure()
    
    # Create 2D histogram
    heatmap, x_edges, y_edges = np.histogram2d(
        gaze_y, gaze_x, bins=bins, 
        range=[[0, screen_dims[1]], [0, screen_dims[0]]]
    )
    
    # Plot heatmap
    im = ax.imshow(heatmap.T, origin='lower', cmap=colormap, aspect='auto')
    
    # Set axis labels
    ax.set_xlabel('Y Position (pixels)')
    ax.set_ylabel('X Position (pixels)')
    ax.set_title(title)
    
    # Add colorbar
    plt.colorbar(im, ax=ax, label='Gaze Count')
    
    return ax


def plot_fixation_density(fixation_data: np.ndarray,
                         screen_dims: Tuple[int, int],
                         title: str = "Fixation Density",
                         colormap: str = 'viridis',
                         ax: Optional[plt.Axes] = None) -> plt.Axes:
    """
    Plot fixation density map.
    
    Args:
        fixation_data: Fixation density data
        screen_dims: Screen dimensions (width, height)
        title: Figure title
        colormap: Colormap to use
        ax: Axes to plot on (if None, creates new figure)
        
    Returns:
        Axes object
    """
    if ax is None:
        fig, ax = create_figure()
    
    im = ax.imshow(fixation_data, cmap=colormap, aspect='auto',
                   extent=[0, screen_dims[0], 0, screen_dims[1]])
    
    ax.set_xlabel('X Position (pixels)')
    ax.set_ylabel('Y Position (pixels)')
    ax.set_title(title)
    
    plt.colorbar(im, ax=ax, label='Fixation Density')
    
    return ax


def plot_time_series(data: pd.DataFrame,
                    time: np.ndarray,
                    conditions: Optional[List[str]] = None,
                    title: str = "Time Series",
                    xlabel: str = "Time (s)",
                    ylabel: str = "Value",
                    colors: Optional[List[str]] = None,
                    ax: Optional[plt.Axes] = None) -> plt.Axes:
    """
    Plot time series data.
    
    Args:
        data: DataFrame with time series data (rows=trials, cols=timepoints)
        time: Time array
        conditions: List of condition names
        title: Figure title
        xlabel: X-axis label
        ylabel: Y-axis label
        colors: List of colors for each condition
        ax: Axes to plot on (if None, creates new figure)
        
    Returns:
        Axes object
    """
    if ax is None:
        fig, ax = create_figure()
    
    if colors is None:
        colors = plt.cm.Set1(np.linspace(0, 1, data.shape[0]))
    
    for i in range(data.shape[0]):
        condition_name = conditions[i] if conditions else f"Trial {i+1}"
        ax.plot(time, data.iloc[i], color=colors[i], label=condition_name, alpha=0.7)
    
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    return ax


def plot_pupil_traces(pupil_data: pd.DataFrame,
                     time: np.ndarray,
                     title: str = "Pupil Size Traces",
                     xlabel: str = "Time (s)",
                     ylabel: str = "Pupil Size",
                     ax: Optional[plt.Axes] = None) -> plt.Axes:
    """
    Plot pupil size traces.
    
    Args:
        pupil_data: DataFrame with pupil data (rows=trials, cols=timepoints)
        time: Time array
        title: Figure title
        xlabel: X-axis label
        ylabel: Y-axis label
        ax: Axes to plot on (if None, creates new figure)
        
    Returns:
        Axes object
    """
    return plot_time_series(pupil_data, time, title=title, 
                          xlabel=xlabel, ylabel=ylabel, ax=ax)


def plot_saccade_velocity(velocity_data: np.ndarray,
                         time: np.ndarray,
                         threshold: Optional[float] = None,
                         title: str = "Saccade Velocity",
                         xlabel: str = "Time (s)",
                         ylabel: str = "Velocity (deg/s)",
                         ax: Optional[plt.Axes] = None) -> plt.Axes:
    """
    Plot saccade velocity profile.
    
    Args:
        velocity_data: Velocity data array
        time: Time array
        threshold: Velocity threshold for saccade detection
        title: Figure title
        xlabel: X-axis label
        ylabel: Y-axis label
        ax: Axes to plot on (if None, creates new figure)
        
    Returns:
        Axes object
    """
    if ax is None:
        fig, ax = create_figure()
    
    ax.plot(time, velocity_data, 'b-', linewidth=1)
    
    if threshold is not None:
        ax.axhline(y=threshold, color='r', linestyle='--', 
                  label=f'Threshold ({threshold} deg/s)')
        ax.legend()
    
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    
    return ax


def plot_condition_comparison(data_dict: Dict[str, np.ndarray],
                            title: str = "Condition Comparison",
                            ylabel: str = "Value",
                            colors: Optional[List[str]] = None,
                            ax: Optional[plt.Axes] = None) -> plt.Axes:
    """
    Plot comparison between conditions using box plots.
    
    Args:
        data_dict: Dictionary with condition names as keys and data arrays as values
        title: Figure title
        ylabel: Y-axis label
        colors: List of colors for each condition
        ax: Axes to plot on (if None, creates new figure)
        
    Returns:
        Axes object
    """
    if ax is None:
        fig, ax = create_figure()
    
    conditions = list(data_dict.keys())
    data_values = list(data_dict.values())
    
    if colors is None:
        colors = plt.cm.Set1(np.linspace(0, 1, len(conditions)))
    
    bp = ax.boxplot(data_values, labels=conditions, patch_artist=True)
    
    # Set colors
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    
    return ax


def plot_correlation_matrix(data: pd.DataFrame,
                          title: str = "Correlation Matrix",
                          colormap: str = 'RdBu_r',
                          ax: Optional[plt.Axes] = None) -> plt.Axes:
    """
    Plot correlation matrix.
    
    Args:
        data: DataFrame with variables to correlate
        title: Figure title
        colormap: Colormap to use
        ax: Axes to plot on (if None, creates new figure)
        
    Returns:
        Axes object
    """
    if ax is None:
        fig, ax = create_figure()
    
    # Calculate correlation matrix
    corr_matrix = data.corr()
    
    # Create heatmap
    im = ax.imshow(corr_matrix, cmap=colormap, vmin=-1, vmax=1, aspect='auto')
    
    # Add correlation values as text
    for i in range(corr_matrix.shape[0]):
        for j in range(corr_matrix.shape[1]):
            text = ax.text(j, i, f'{corr_matrix.iloc[i, j]:.2f}',
                          ha="center", va="center", color="black")
    
    # Set labels
    ax.set_xticks(range(len(corr_matrix.columns)))
    ax.set_yticks(range(len(corr_matrix.columns)))
    ax.set_xticklabels(corr_matrix.columns, rotation=45, ha='right')
    ax.set_yticklabels(corr_matrix.columns)
    
    ax.set_title(title)
    plt.colorbar(im, ax=ax, label='Correlation')
    
    return ax


def create_summary_plot(gaze_data: Dict[str, np.ndarray],
                       pupil_data: Optional[Dict[str, np.ndarray]] = None,
                       time: Optional[np.ndarray] = None,
                       title: str = "Eye-Tracking Summary",
                       save_path: Optional[Union[str, Path]] = None) -> plt.Figure:
    """
    Create a comprehensive summary plot of eye-tracking data.
    
    Args:
        gaze_data: Dictionary with gaze data for different conditions
        pupil_data: Dictionary with pupil data for different conditions
        time: Time array
        title: Figure title
        save_path: Path to save the figure
        
    Returns:
        Figure object
    """
    n_plots = 2 if pupil_data else 1
    fig, axes = create_figure((n_plots, 2), figsize=(15, 5*n_plots))
    
    if n_plots == 1:
        axes = axes.reshape(1, -1)
    
    # Plot 1: Gaze heatmap
    if 'all' in gaze_data:
        plot_gaze_heatmap(gaze_data['all'][0], gaze_data['all'][1], 
                         (1920, 1080), "Gaze Heatmap", ax=axes[0, 0])
    
    # Plot 2: Fixation density
    if 'fixation_density' in gaze_data:
        plot_fixation_density(gaze_data['fixation_density'], 
                            (1920, 1080), "Fixation Density", ax=axes[0, 1])
    
    # Plot 3: Pupil traces (if available)
    if pupil_data and time is not None:
        if 'all' in pupil_data:
            plot_pupil_traces(pd.DataFrame(pupil_data['all']), time, 
                            "Pupil Size Traces", ax=axes[1, 0])
        
        # Plot 4: Condition comparison
        if len(pupil_data) > 1:
            plot_condition_comparison(pupil_data, "Pupil Size by Condition", 
                                    "Pupil Size", ax=axes[1, 1])
    
    fig.suptitle(title, fontsize=16)
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, "summary_plot", save_path)
    
    return fig 