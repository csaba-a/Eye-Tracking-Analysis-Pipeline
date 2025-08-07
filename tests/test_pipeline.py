"""
Tests for the eye-tracking analysis pipeline.
"""

import unittest
import tempfile
import shutil
from pathlib import Path
import sys

# Add the src directory to the Python path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from eye_tracking_pipeline import EyeTrackingPipeline
from eye_tracking_pipeline.utils.config import Config


class TestPipeline(unittest.TestCase):
    """Test cases for the eye-tracking pipeline."""
    
    def setUp(self):
        """Set up test environment."""
        self.temp_dir = tempfile.mkdtemp()
        self.pipeline = EyeTrackingPipeline()
    
    def tearDown(self):
        """Clean up test environment."""
        shutil.rmtree(self.temp_dir)
    
    def test_pipeline_initialization(self):
        """Test that the pipeline initializes correctly."""
        self.assertIsNotNone(self.pipeline)
        self.assertIsNotNone(self.pipeline.config)
        
        # Check that all components are initialized
        self.assertIsNotNone(self.pipeline.converter)
        self.assertIsNotNone(self.pipeline.parser)
        self.assertIsNotNone(self.pipeline.analyzer)
        self.assertIsNotNone(self.pipeline.quality_checker)
        self.assertIsNotNone(self.pipeline.visualizer)
        self.assertIsNotNone(self.pipeline.statistics)
    
    def test_config_loading(self):
        """Test configuration loading."""
        config = self.pipeline.config
        
        # Check that required sections exist
        self.assertIn('experiment', config.config)
        self.assertIn('analysis', config.config)
        self.assertIn('quality_control', config.config)
        
        # Check experiment configuration
        experiment = config.config['experiment']
        self.assertEqual(experiment['name'], 'COGITATE_PhaseII')
        self.assertIn('MEG', experiment['modalities'])
    
    def test_config_get_method(self):
        """Test configuration get method."""
        config = self.pipeline.config
        
        # Test getting nested values
        sampling_freq = config.get('analysis.sampling_frequency')
        self.assertEqual(sampling_freq, 500)
        
        # Test getting non-existent values
        non_existent = config.get('non.existent.value', 'default')
        self.assertEqual(non_existent, 'default')
    
    def test_pipeline_info(self):
        """Test pipeline info method."""
        info = self.pipeline.get_pipeline_info()
        
        self.assertIn('version', info)
        self.assertIn('config', info)
        self.assertIn('components', info)
        
        self.assertEqual(info['version'], '1.0.0')
        self.assertIn('converter', info['components'])
    
    def test_quality_thresholds(self):
        """Test quality control thresholds."""
        thresholds = self.pipeline.quality_checker._get_quality_thresholds()
        
        self.assertIn('min_fixation_percent', thresholds)
        self.assertIn('max_blink_rate', thresholds)
        self.assertIn('min_trial_count', thresholds)
        
        # Check that thresholds are reasonable
        self.assertGreater(thresholds['min_fixation_percent'], 0)
        self.assertLess(thresholds['min_fixation_percent'], 1)
        self.assertGreater(thresholds['max_blink_rate'], 0)
        self.assertLess(thresholds['max_blink_rate'], 1)


class TestConfig(unittest.TestCase):
    """Test cases for the configuration module."""
    
    def test_config_creation(self):
        """Test configuration creation."""
        config = Config()
        
        self.assertIsNotNone(config.config)
        self.assertIn('experiment', config.config)
    
    def test_config_validation(self):
        """Test configuration validation."""
        config = Config()
        
        # Check that derived parameters are calculated
        analysis = config.config['analysis']
        self.assertIn('trial_time_points', analysis)
        
        # Check that trial_time_points is calculated correctly
        fs = analysis['sampling_frequency']
        pre_stim = analysis['pre_stim']
        post_stim = analysis['post_stim']
        expected_trial_points = int((pre_stim + post_stim) * fs)
        
        self.assertEqual(analysis['trial_time_points'], expected_trial_points)
    
    def test_display_params(self):
        """Test display parameters retrieval."""
        config = Config()
        
        # Test getting display params for known lab
        params = config.get_display_params('SA')
        self.assertIn('screen_width', params)
        self.assertIn('screen_height', params)
        self.assertIn('viewing_distance', params)
        
        # Test getting display params for unknown lab
        params = config.get_display_params('UNKNOWN')
        self.assertIn('screen_width', params)
        self.assertIn('screen_height', params)
        self.assertIn('viewing_distance', params)
    
    def test_analysis_params(self):
        """Test analysis parameters retrieval."""
        config = Config()
        
        # Test MEG parameters
        params = config.get_analysis_params('MEG')
        self.assertEqual(params['trial_time_points'], 3500)
        
        # Test ECoG parameters
        params = config.get_analysis_params('ECoG')
        self.assertEqual(params['trial_time_points'], 1750)


if __name__ == '__main__':
    unittest.main() 