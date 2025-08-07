"""
Visualization module for eye-tracking analysis.
"""

import numpy as np
import pandas as pd
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union

from ..utils.plotting import (
    create_figure, save_figure, plot_gaze_heatmap, plot_fixation_density,
    plot_time_series, plot_pupil_traces, plot_saccade_velocity,
    plot_condition_comparison, plot_error_line, create_summary_plot
)
from ..utils.config import Config

logger = logging.getLogger(__name__)


class Visualizer:
    """
    Visualization module for eye-tracking analysis.
    
    Creates plots and figures for analysis results.
    """
    
    def __init__(self, config: Config):
        """
        Initialize visualizer.
        
        Args:
            config: Configuration object
        """
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Get visualization parameters
        self.viz_params = config.get('visualization', {})
        self.dpi = self.viz_params.get('dpi', 300)
        self.save_formats = self.viz_params.get('save_formats', ['png', 'pdf'])
    
    def create_plots(self, processed_data: Dict[str, Any],
                    analysis_results: Dict[str, Any],
                    output_dir: Union[str, Path],
                    subject_id: str = "Unknown",
                    session_name: str = "Unknown") -> None:
        """
        Create all plots for a subject/session.
        
        Args:
            processed_data: Dictionary containing processed data
            analysis_results: Dictionary containing analysis results
            output_dir: Directory to save plots
            subject_id: Subject identifier
            session_name: Session name
        """
        self.logger.info(f"Creating plots for {subject_id} - {session_name}")
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Extract data
        trial_data = processed_data['trial_data']
        trial_info = processed_data['trial_info']
        analysis_params = processed_data['analysis_params']
        
        # Create individual plots
        self._create_gaze_plots(trial_data, analysis_results, output_dir, subject_id, session_name)
        self._create_fixation_plots(trial_data, analysis_results, output_dir, subject_id, session_name)
        self._create_pupil_plots(trial_data, analysis_results, output_dir, subject_id, session_name)
        self._create_saccade_plots(processed_data, analysis_results, output_dir, subject_id, session_name)
        self._create_quality_plots(analysis_results, output_dir, subject_id, session_name)
        
        # Create summary plot
        self._create_summary_plot(processed_data, analysis_results, output_dir, subject_id, session_name)
        
        self.logger.info(f"Plots saved to {output_dir}")
    
    def _create_gaze_plots(self, trial_data: List[pd.DataFrame],
                          analysis_results: Dict[str, Any],
                          output_dir: Path,
                          subject_id: str,
                          session_name: str) -> None:
        """Create gaze-related plots."""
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
        
        # Create gaze heatmap
        fig, ax = create_figure()
        plot_gaze_heatmap(
            np.concatenate(gaze_x_all),
            np.concatenate(gaze_y_all),
            (1920, 1080),
            title=f"Gaze Heatmap - {subject_id}",
            ax=ax
        )
        save_figure(fig, f"{subject_id}_{session_name}_gaze_heatmap", output_dir, self.save_formats, self.dpi)
        
        # Create gaze traces over time
        if len(trial_data) > 0:
            fig, ax = create_figure()
            time_points = np.arange(len(trial_data[0])) / 500  # Assuming 500 Hz
            
            # Plot first few trials
            for i in range(min(5, len(trial_data))):
                if 'left_x' in trial_data[i].columns:
                    ax.plot(time_points, trial_data[i]['left_x'], alpha=0.7, label=f'Trial {i+1}')
                else:
                    ax.plot(time_points, trial_data[i]['right_x'], alpha=0.7, label=f'Trial {i+1}')
            
            ax.set_title(f"Gaze X Position Over Time - {subject_id}")
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("X Position (pixels)")
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            save_figure(fig, f"{subject_id}_{session_name}_gaze_traces", output_dir, self.save_formats, self.dpi)
    
    def _create_fixation_plots(self, trial_data: List[pd.DataFrame],
                             analysis_results: Dict[str, Any],
                             output_dir: Path,
                             subject_id: str,
                             session_name: str) -> None:
        """Create fixation-related plots."""
        # Extract fixation density
        if 'fixation_analysis' in analysis_results:
            fixation_density = analysis_results['fixation_analysis'].get('fixation_density')
            
            if fixation_density is not None:
                fig, ax = create_figure()
                plot_fixation_density(
                    fixation_density,
                    (1920, 1080),
                    title=f"Fixation Density - {subject_id}",
                    ax=ax
                )
                save_figure(fig, f"{subject_id}_{session_name}_fixation_density", output_dir, self.save_formats, self.dpi)
        
        # Create fixation metrics plot
        if 'fixation_analysis' in analysis_results:
            metrics = analysis_results['fixation_analysis'].get('fixation_metrics', {})
            
            if metrics:
                fig, ax = create_figure()
                
                metric_names = ['Mean Distance', 'Std Distance', 'Median Distance', 'Fixation %']
                metric_values = [
                    metrics.get('mean_distance_from_center', 0),
                    metrics.get('std_distance_from_center', 0),
                    metrics.get('median_distance_from_center', 0),
                    metrics.get('percent_within_fixation_window', 0) * 100
                ]
                
                bars = ax.bar(metric_names, metric_values, color='skyblue', alpha=0.7)
                ax.set_title(f"Fixation Metrics - {subject_id}")
                ax.set_ylabel("Value")
                ax.grid(True, alpha=0.3)
                
                # Add value labels on bars
                for bar, value in zip(bars, metric_values):
                    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                           f'{value:.2f}', ha='center', va='bottom')
                
                save_figure(fig, f"{subject_id}_{session_name}_fixation_metrics", output_dir, self.save_formats, self.dpi)
    
    def _create_pupil_plots(self, trial_data: List[pd.DataFrame],
                          analysis_results: Dict[str, Any],
                          output_dir: Path,
                          subject_id: str,
                          session_name: str) -> None:
        """Create pupil-related plots."""
        # Extract pupil data
        pupil_data = []
        
        for trial_df in trial_data:
            if 'left_pupil' in trial_df.columns and not trial_df['left_pupil'].isna().all():
                pupil_data.append(trial_df['left_pupil'].values)
            elif 'right_pupil' in trial_df.columns and not trial_df['right_pupil'].isna().all():
                pupil_data.append(trial_df['right_pupil'].values)
        
        if pupil_data:
            # Create pupil traces
            fig, ax = create_figure()
            time_points = np.arange(len(pupil_data[0])) / 500  # Assuming 500 Hz
            
            # Plot first few trials
            for i in range(min(5, len(pupil_data))):
                ax.plot(time_points, pupil_data[i], alpha=0.7, label=f'Trial {i+1}')
            
            ax.set_title(f"Pupil Size Traces - {subject_id}")
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Pupil Size")
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            save_figure(fig, f"{subject_id}_{session_name}_pupil_traces", output_dir, self.save_formats, self.dpi)
            
            # Create pupil timecourse
            if 'pupil_analysis' in analysis_results:
                time_analysis = analysis_results['pupil_analysis'].get('time_analysis', {})
                
                if time_analysis:
                    fig, ax = create_figure()
                    
                    time_points = np.array(time_analysis.get('time_points', []))
                    mean_response = np.array(time_analysis.get('mean_response', []))
                    sem_response = np.array(time_analysis.get('sem_response', []))
                    
                    if len(time_points) > 0:
                        ax.plot(time_points, mean_response, 'b-', linewidth=2, label='Mean Response')
                        ax.fill_between(time_points, mean_response - sem_response, 
                                      mean_response + sem_response, alpha=0.3, color='blue')
                        
                        # Add baseline line
                        baseline_mean = time_analysis.get('baseline_mean', 0)
                        ax.axhline(y=baseline_mean, color='r', linestyle='--', alpha=0.7, label='Baseline')
                        
                        ax.set_title(f"Pupil Response Timecourse - {subject_id}")
                        ax.set_xlabel("Time (s)")
                        ax.set_ylabel("Pupil Size (normalized)")
                        ax.legend()
                        ax.grid(True, alpha=0.3)
                        
                        save_figure(fig, f"{subject_id}_{session_name}_pupil_timecourse", output_dir, self.save_formats, self.dpi)
    
    def _create_saccade_plots(self, processed_data: Dict[str, Any],
                            analysis_results: Dict[str, Any],
                            output_dir: Path,
                            subject_id: str,
                            session_name: str) -> None:
        """Create saccade-related plots."""
        saccade_info = processed_data.get('saccade_info', [])
        
        if saccade_info and 'saccade_analysis' in analysis_results:
            saccade_analysis = analysis_results['saccade_analysis']
            
            # Create saccade metrics plot
            metrics = saccade_analysis.get('saccade_metrics', {})
            
            if metrics:
                fig, ax = create_figure()
                
                metric_names = ['Duration', 'Amplitude', 'Peak Velocity', 'Rate']
                metric_values = [
                    metrics.get('mean_duration', 0),
                    metrics.get('mean_amplitude', 0),
                    metrics.get('mean_peak_velocity', 0),
                    metrics.get('saccade_rate', 0)
                ]
                
                bars = ax.bar(metric_names, metric_values, color='lightgreen', alpha=0.7)
                ax.set_title(f"Saccade Metrics - {subject_id}")
                ax.set_ylabel("Value")
                ax.grid(True, alpha=0.3)
                
                # Add value labels on bars
                for bar, value in zip(bars, metric_values):
                    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                           f'{value:.3f}', ha='center', va='bottom')
                
                save_figure(fig, f"{subject_id}_{session_name}_saccade_metrics", output_dir, self.save_formats, self.dpi)
            
            # Create saccade direction plot
            directions = saccade_analysis.get('saccade_directions', {})
            direction_counts = directions.get('direction_counts', {})
            
            if direction_counts:
                fig, ax = create_figure()
                
                directions_list = list(direction_counts.keys())
                counts_list = list(direction_counts.values())
                
                bars = ax.bar(directions_list, counts_list, color='orange', alpha=0.7)
                ax.set_title(f"Saccade Directions - {subject_id}")
                ax.set_ylabel("Count")
                ax.grid(True, alpha=0.3)
                
                # Add value labels on bars
                for bar, count in zip(bars, counts_list):
                    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                           str(count), ha='center', va='bottom')
                
                save_figure(fig, f"{subject_id}_{session_name}_saccade_directions", output_dir, self.save_formats, self.dpi)
    
    def _create_quality_plots(self, analysis_results: Dict[str, Any],
                            output_dir: Path,
                            subject_id: str,
                            session_name: str) -> None:
        """Create quality-related plots."""
        # This would be implemented if quality results are included in analysis_results
        # For now, this is a placeholder
        pass
    
    def _create_summary_plot(self, processed_data: Dict[str, Any],
                           analysis_results: Dict[str, Any],
                           output_dir: Path,
                           subject_id: str,
                           session_name: str) -> None:
        """Create a comprehensive summary plot."""
        # Extract data for summary plot
        trial_data = processed_data['trial_data']
        
        # Prepare gaze data
        gaze_x_all = []
        gaze_y_all = []
        pupil_data = {}
        
        for i, trial_df in enumerate(trial_data):
            if 'left_x' in trial_df.columns and not trial_df['left_x'].isna().all():
                gaze_x_all.append(trial_df['left_x'].values)
                gaze_y_all.append(trial_df['left_y'].values)
            else:
                gaze_x_all.append(trial_df['right_x'].values)
                gaze_y_all.append(trial_df['right_y'].values)
            
            # Extract pupil data
            if 'left_pupil' in trial_df.columns and not trial_df['left_pupil'].isna().all():
                pupil_data[f'trial_{i}'] = trial_df['left_pupil'].values
            elif 'right_pupil' in trial_df.columns and not trial_df['right_pupil'].isna().all():
                pupil_data[f'trial_{i}'] = trial_df['right_pupil'].values
        
        # Create summary plot
        gaze_data = {
            'all': (np.concatenate(gaze_x_all), np.concatenate(gaze_y_all))
        }
        
        if 'fixation_analysis' in analysis_results:
            fixation_density = analysis_results['fixation_analysis'].get('fixation_density')
            if fixation_density is not None:
                gaze_data['fixation_density'] = fixation_density
        
        time_points = np.arange(len(trial_data[0])) / 500 if trial_data else None
        
        fig = create_summary_plot(
            gaze_data=gaze_data,
            pupil_data=pupil_data if pupil_data else None,
            time=time_points,
            title=f"Eye-Tracking Summary - {subject_id}",
            save_path=output_dir
        )
        
        save_figure(fig, f"{subject_id}_{session_name}_summary", output_dir, self.save_formats, self.dpi)
    
    def create_group_plots(self, batch_results: List[Dict[str, Any]],
                          group_stats: Dict[str, Any],
                          output_dir: Union[str, Path]) -> None:
        """
        Create group-level plots.
        
        Args:
            batch_results: List of results from batch processing
            group_stats: Group statistics
            output_dir: Directory to save plots
        """
        self.logger.info("Creating group-level plots")
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Extract successful subjects
        successful_results = [r for r in batch_results if 'error' not in r]
        
        if not successful_results:
            self.logger.warning("No successful subjects found for group plots")
            return
        
        # Create group comparison plots
        self._create_group_comparison_plots(successful_results, group_stats, output_dir)
        self._create_group_quality_plots(successful_results, output_dir)
        self._create_group_summary_plots(successful_results, group_stats, output_dir)
        
        self.logger.info(f"Group plots saved to {output_dir}")
    
    def _create_group_comparison_plots(self, successful_results: List[Dict[str, Any]],
                                     group_stats: Dict[str, Any],
                                     output_dir: Path) -> None:
        """Create group comparison plots."""
        # Extract metrics for comparison
        fixation_metrics = []
        pupil_metrics = []
        saccade_metrics = []
        subject_ids = []
        
        for result in successful_results:
            subject_id = result.get('subject_id', 'Unknown')
            subject_ids.append(subject_id)
            
            # Extract fixation metrics
            if 'analysis_results' in result:
                analysis_results = result['analysis_results']
                for session_name, session_results in analysis_results.items():
                    if 'fixation_analysis' in session_results:
                        metrics = session_results['fixation_analysis'].get('fixation_metrics', {})
                        fixation_metrics.append({
                            'subject_id': subject_id,
                            'mean_distance': metrics.get('mean_distance_from_center', 0),
                            'fixation_percent': metrics.get('percent_within_fixation_window', 0)
                        })
                    
                    if 'pupil_analysis' in session_results:
                        metrics = session_results['pupil_analysis'].get('pupil_metrics', {})
                        pupil_metrics.append({
                            'subject_id': subject_id,
                            'response_amplitude': metrics.get('response_amplitude', 0),
                            'peak_time': metrics.get('peak_time', 0)
                        })
                    
                    if 'saccade_analysis' in session_results:
                        metrics = session_results['saccade_analysis'].get('saccade_metrics', {})
                        saccade_metrics.append({
                            'subject_id': subject_id,
                            'mean_duration': metrics.get('mean_duration', 0),
                            'mean_amplitude': metrics.get('mean_amplitude', 0)
                        })
        
        # Create comparison plots
        if fixation_metrics:
            fig, ax = create_figure()
            
            distances = [m['mean_distance'] for m in fixation_metrics]
            ax.hist(distances, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
            ax.set_title("Distribution of Mean Distance from Center")
            ax.set_xlabel("Mean Distance (pixels)")
            ax.set_ylabel("Number of Subjects")
            ax.grid(True, alpha=0.3)
            
            save_figure(fig, "group_fixation_distribution", output_dir, self.save_formats, self.dpi)
        
        if pupil_metrics:
            fig, ax = create_figure()
            
            amplitudes = [m['response_amplitude'] for m in pupil_metrics]
            ax.hist(amplitudes, bins=20, alpha=0.7, color='lightcoral', edgecolor='black')
            ax.set_title("Distribution of Pupil Response Amplitude")
            ax.set_xlabel("Response Amplitude")
            ax.set_ylabel("Number of Subjects")
            ax.grid(True, alpha=0.3)
            
            save_figure(fig, "group_pupil_distribution", output_dir, self.save_formats, self.dpi)
    
    def _create_group_quality_plots(self, successful_results: List[Dict[str, Any]],
                                  output_dir: Path) -> None:
        """Create group quality plots."""
        # Extract quality scores
        quality_scores = []
        subject_ids = []
        
        for result in successful_results:
            subject_id = result.get('subject_id', 'Unknown')
            subject_ids.append(subject_id)
            
            if 'quality_results' in result:
                quality_results = result['quality_results']
                for session_name, session_quality in quality_results.items():
                    overall_quality = session_quality.get('overall_quality', {})
                    quality_scores.append(overall_quality.get('score', 0))
        
        if quality_scores:
            fig, ax = create_figure()
            
            ax.hist(quality_scores, bins=20, alpha=0.7, color='lightgreen', edgecolor='black')
            ax.set_title("Distribution of Quality Scores")
            ax.set_xlabel("Quality Score")
            ax.set_ylabel("Number of Subjects")
            ax.grid(True, alpha=0.3)
            
            # Add mean line
            mean_score = np.mean(quality_scores)
            ax.axvline(x=mean_score, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_score:.2f}')
            ax.legend()
            
            save_figure(fig, "group_quality_distribution", output_dir, self.save_formats, self.dpi)
    
    def _create_group_summary_plots(self, successful_results: List[Dict[str, Any]],
                                  group_stats: Dict[str, Any],
                                  output_dir: Path) -> None:
        """Create group summary plots."""
        # Create summary statistics plot
        fig, ax = create_figure()
        
        # Extract summary statistics
        n_subjects = len(successful_results)
        total_trials = sum(len(r.get('processed_data', {})) for r in successful_results)
        
        # Create summary bar plot
        categories = ['Subjects', 'Total Trials', 'Successful Processing']
        values = [n_subjects, total_trials, n_subjects]
        
        bars = ax.bar(categories, values, color=['skyblue', 'lightgreen', 'lightcoral'], alpha=0.7)
        ax.set_title("Group Summary Statistics")
        ax.set_ylabel("Count")
        ax.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                   str(value), ha='center', va='bottom')
        
        save_figure(fig, "group_summary_statistics", output_dir, self.save_formats, self.dpi) 