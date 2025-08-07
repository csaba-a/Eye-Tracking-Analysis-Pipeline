"""
Eye-Tracking Analysis Pipeline

A comprehensive pipeline for analyzing eye-tracking data from EyeLink systems.
Designed for multi-site collaborative projects with support for MEG, fMRI, and ECoG modalities.
"""

__version__ = "1.0.0"
__author__ = "Csaba Kozma"
__email__ = "contact@example.com"

from .core.pipeline import EyeTrackingPipeline
from .core.analyzer import Analyzer
from .core.quality_control import QualityChecker
from .core.visualization import Visualizer
from .utils.config import Config

__all__ = [
    "EyeTrackingPipeline",
    "Analyzer", 
    "QualityChecker",
    "Visualizer",
    "Config",
] 