"""
Configuration management for the eye-tracking pipeline.
"""

import os
import yaml
from pathlib import Path
from typing import Dict, Any, Optional, Union
import logging

logger = logging.getLogger(__name__)


class Config:
    """
    Configuration manager for the eye-tracking pipeline.
    
    Handles loading, validation, and access to configuration parameters.
    """
    
    def __init__(self, config_path: Optional[Union[str, Path]] = None):
        """
        Initialize configuration.
        
        Args:
            config_path: Path to configuration file. If None, loads default config.
        """
        self.config_path = config_path
        self.config = {}
        self.load_config()
    
    def load_config(self) -> None:
        """Load configuration from file or create default."""
        if self.config_path is None:
            self._load_default_config()
        else:
            self._load_from_file(self.config_path)
        
        self._validate_config()
        self._setup_paths()
    
    def _load_default_config(self) -> None:
        """Load default configuration."""
        default_config = {
            "experiment": {
                "name": "MultiSite_EyeTracking",
                "description": "Eye-tracking analysis for multi-site collaborative projects",
                "modalities": ["MEG", "fMRI", "ECoG"],
                "version": "1.0.0"
            },
            "paths": {
                "raw_data": "./data/raw",
                "processed_data": "./data/processed", 
                "output": "./results",
                "logs": "./logs",
                "figures": "./figures",
                "reports": "./reports"
            },
            "analysis": {
                "sampling_frequency": 500,
                "fixation_window": 3.0,
                "picture_size": 2.0,
                "pre_stim": 0.5,
                "post_stim": 3.0,
                "accepted_shift": 2.0
            },
            "quality_control": {
                "min_fixation_percent": 0.7,
                "max_blink_rate": 0.1,
                "min_trial_count": 50,
                "max_missing_data": 0.2,
                "reference_angle": 3.0
            },
            "processing": {
                "parallel": True,
                "n_jobs": 4,
                "save_intermediate": False,
                "overwrite": False
            },
            "visualization": {
                "dpi": 300,
                "figure_size": [12, 8],
                "colormap": "viridis",
                "save_formats": ["png", "pdf"]
            },
            "logging": {
                "level": "INFO",
                "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
                "file": "pipeline.log",
                "console": True
            }
        }
        self.config = default_config
    
    def _load_from_file(self, config_path: Union[str, Path]) -> None:
        """Load configuration from YAML file."""
        config_path = Path(config_path)
        
        if not config_path.exists():
            logger.warning(f"Config file {config_path} not found. Using default config.")
            self._load_default_config()
            return
        
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                self.config = yaml.safe_load(f)
            logger.info(f"Loaded configuration from {config_path}")
        except Exception as e:
            logger.error(f"Error loading config from {config_path}: {e}")
            logger.info("Using default configuration")
            self._load_default_config()
    
    def _validate_config(self) -> None:
        """Validate configuration parameters."""
        required_sections = ['experiment', 'paths', 'analysis', 'quality_control']
        
        for section in required_sections:
            if section not in self.config:
                logger.warning(f"Missing required config section: {section}")
                self.config[section] = {}
        
        # Validate analysis parameters
        analysis = self.config.get('analysis', {})
        if 'sampling_frequency' not in analysis:
            analysis['sampling_frequency'] = 500
        if 'fixation_window' not in analysis:
            analysis['fixation_window'] = 3.0
        
        # Calculate derived parameters
        fs = analysis['sampling_frequency']
        pre_stim = analysis.get('pre_stim', 0.5)
        post_stim = analysis.get('post_stim', 3.0)
        analysis['trial_time_points'] = int((pre_stim + post_stim) * fs)
    
    def _setup_paths(self) -> None:
        """Setup and create necessary directories."""
        paths = self.config.get('paths', {})
        
        for path_name, path_value in paths.items():
            if isinstance(path_value, str):
                path_obj = Path(path_value)
                if not path_obj.is_absolute():
                    # Make relative to current working directory
                    path_obj = Path.cwd() / path_value
                
                # Create directory if it doesn't exist
                if path_name in ['output', 'logs', 'figures', 'reports']:
                    path_obj.mkdir(parents=True, exist_ok=True)
                
                paths[path_name] = str(path_obj)
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value using dot notation.
        
        Args:
            key: Configuration key (e.g., 'analysis.sampling_frequency')
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        keys = key.split('.')
        value = self.config
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    def set(self, key: str, value: Any) -> None:
        """
        Set configuration value using dot notation.
        
        Args:
            key: Configuration key (e.g., 'analysis.sampling_frequency')
            value: Value to set
        """
        keys = key.split('.')
        config = self.config
        
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        config[keys[-1]] = value
    
    def get_display_params(self, lab_code: str) -> Dict[str, Any]:
        """
        Get display parameters for a specific lab.
        
        Args:
            lab_code: Laboratory code (e.g., 'SA', 'SB')
            
        Returns:
            Dictionary with screen size and viewing distance
        """
        display = self.config.get('display', {})
        screen_sizes = display.get('screen_sizes', {})
        viewing_distances = display.get('viewing_distances', {})
        
        if lab_code not in screen_sizes:
            logger.warning(f"Unknown lab code: {lab_code}. Using default values.")
            return {
                'screen_width': 60.0,
                'screen_height': 34.0,
                'viewing_distance': 100.0
            }
        
        screen_size = screen_sizes[lab_code]
        viewing_distance = viewing_distances.get(lab_code, 100.0)
        
        return {
            'screen_width': screen_size[0],
            'screen_height': screen_size[1],
            'viewing_distance': viewing_distance
        }
    
    def get_analysis_params(self, modality: str) -> Dict[str, Any]:
        """
        Get analysis parameters for a specific modality.
        
        Args:
            modality: Data modality ('MEG', 'fMRI', 'ECoG')
            
        Returns:
            Dictionary with analysis parameters
        """
        analysis = self.config.get('analysis', {}).copy()
        
        # Adjust parameters based on modality
        if modality == 'ECoG':
            analysis['trial_time_points'] = 1750
        elif modality in ['MEG', 'fMRI']:
            analysis['trial_time_points'] = 3500
        
        return analysis
    
    def save(self, path: Union[str, Path]) -> None:
        """
        Save current configuration to file.
        
        Args:
            path: Path to save configuration file
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            with open(path, 'w', encoding='utf-8') as f:
                yaml.dump(self.config, f, default_flow_style=False, indent=2)
            logger.info(f"Configuration saved to {path}")
        except Exception as e:
            logger.error(f"Error saving configuration to {path}: {e}")
    
    def __getitem__(self, key: str) -> Any:
        """Allow dictionary-style access to configuration."""
        return self.get(key)
    
    def __setitem__(self, key: str, value: Any) -> None:
        """Allow dictionary-style setting of configuration."""
        self.set(key, value)
    
    def __contains__(self, key: str) -> bool:
        """Check if key exists in configuration."""
        return self.get(key) is not None
    
    def to_dict(self) -> Dict[str, Any]:
        """Return configuration as dictionary."""
        return self.config.copy() 