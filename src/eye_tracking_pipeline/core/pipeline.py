"""
Main pipeline for eye-tracking analysis.
"""

import os
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Union, Any
from joblib import Parallel, delayed
import pandas as pd
import numpy as np

from .converter import EDFConverter
from .parser import DataParser
from .analyzer import Analyzer
from .quality_control import QualityChecker
from .visualization import Visualizer
from .statistics import Statistics
from ..utils.config import Config

logger = logging.getLogger(__name__)


class EyeTrackingPipeline:
    """
    Main pipeline for eye-tracking data analysis.
    
    This class orchestrates the entire workflow from EDF conversion
    to final analysis and visualization.
    """
    
    def __init__(self, config_path: Optional[Union[str, Path]] = None):
        """
        Initialize the eye-tracking pipeline.
        
        Args:
            config_path: Path to configuration file. If None, uses default config.
        """
        # Load configuration
        self.config = Config(config_path)
        
        # Setup logging
        self._setup_logging()
        
        # Initialize components
        self.converter = EDFConverter()
        self.parser = DataParser(self.config)
        self.analyzer = Analyzer(self.config)
        self.quality_checker = QualityChecker(self.config)
        self.visualizer = Visualizer(self.config)
        self.statistics = Statistics(self.config)
        
        logger.info("Eye-tracking pipeline initialized")
    
    def _setup_logging(self) -> None:
        """Setup logging configuration."""
        log_config = self.config.get('logging', {})
        log_level = getattr(logging, log_config.get('level', 'INFO'))
        log_format = log_config.get('format', 
                                  '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        
        # Configure root logger
        logging.basicConfig(
            level=log_level,
            format=log_format,
            handlers=[
                logging.StreamHandler(),  # Console handler
                logging.FileHandler(self.config.get('paths.logs') + '/pipeline.log')
            ]
        )
    
    def process_subject(self, subject_id: str, 
                       modality: str = "MEG",
                       input_dir: Optional[Union[str, Path]] = None,
                       output_dir: Optional[Union[str, Path]] = None,
                       overwrite: bool = False) -> Dict[str, Any]:
        """
        Process a single subject's eye-tracking data.
        
        Args:
            subject_id: Subject identifier
            modality: Data modality ('MEG', 'fMRI', 'ECoG')
            input_dir: Input directory containing EDF files
            output_dir: Output directory for results
            overwrite: Whether to overwrite existing results
            
        Returns:
            Dictionary containing all analysis results
        """
        logger.info(f"Processing subject: {subject_id}")
        start_time = time.time()
        
        # Setup paths
        if input_dir is None:
            input_dir = Path(self.config.get('paths.raw_data')) / subject_id
        else:
            input_dir = Path(input_dir)
        
        if output_dir is None:
            output_dir = Path(self.config.get('paths.output')) / f"subject_{subject_id}"
        else:
            output_dir = Path(output_dir)
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Check if results already exist
        results_file = output_dir / "analysis_results.json"
        if results_file.exists() and not overwrite:
            logger.info(f"Results already exist for {subject_id}, loading...")
            return self._load_results(results_file)
        
        try:
            # Step 1: Convert EDF to ASCII
            logger.info("Step 1: Converting EDF to ASCII")
            edf_files = list(input_dir.glob("*.edf"))
            
            if not edf_files:
                raise FileNotFoundError(f"No EDF files found in {input_dir}")
            
            converted_files = []
            for edf_file in edf_files:
                asc_file = self.converter.convert_file(edf_file, input_dir, overwrite)
                converted_files.append(asc_file)
            
            # Step 2: Parse and process data
            logger.info("Step 2: Parsing and processing data")
            processed_data = {}
            
            for asc_file in converted_files:
                session_data = self.parser.process_data(asc_file, modality)
                session_name = asc_file.stem
                processed_data[session_name] = session_data
            
            # Step 3: Quality control
            logger.info("Step 3: Quality control")
            quality_results = {}
            
            for session_name, session_data in processed_data.items():
                quality_results[session_name] = self.quality_checker.assess_quality(
                    session_data, modality
                )
            
            # Step 4: Analysis
            logger.info("Step 4: Running analysis")
            analysis_results = {}
            
            for session_name, session_data in processed_data.items():
                analysis_results[session_name] = self.analyzer.analyze_data(
                    session_data, modality
                )
            
            # Step 5: Visualization
            logger.info("Step 5: Creating visualizations")
            figure_path = output_dir / "figures"
            figure_path.mkdir(exist_ok=True)
            
            for session_name, session_data in processed_data.items():
                self.visualizer.create_plots(
                    session_data, 
                    analysis_results[session_name],
                    figure_path,
                    subject_id=subject_id,
                    session_name=session_name
                )
            
            # Step 6: Compile results
            logger.info("Step 6: Compiling results")
            results = {
                'subject_id': subject_id,
                'modality': modality,
                'processing_time': time.time() - start_time,
                'processed_data': processed_data,
                'quality_results': quality_results,
                'analysis_results': analysis_results,
                'config': self.config.to_dict()
            }
            
            # Save results
            self._save_results(results, output_dir)
            
            logger.info(f"Successfully processed subject {subject_id} "
                       f"in {time.time() - start_time:.2f} seconds")
            
            return results
            
        except Exception as e:
            logger.error(f"Error processing subject {subject_id}: {e}")
            raise
    
    def process_batch(self, subject_list: List[str],
                     modality: str = "MEG",
                     input_dir: Optional[Union[str, Path]] = None,
                     output_dir: Optional[Union[str, Path]] = None,
                     parallel: bool = True,
                     n_jobs: Optional[int] = None,
                     overwrite: bool = False) -> Dict[str, Any]:
        """
        Process multiple subjects in batch.
        
        Args:
            subject_list: List of subject IDs to process
            modality: Data modality
            input_dir: Input directory containing subject folders
            output_dir: Output directory for results
            parallel: Whether to process subjects in parallel
            n_jobs: Number of parallel jobs (if None, uses config default)
            overwrite: Whether to overwrite existing results
            
        Returns:
            Dictionary containing results for all subjects
        """
        logger.info(f"Processing batch of {len(subject_list)} subjects")
        start_time = time.time()
        
        if n_jobs is None:
            n_jobs = self.config.get('processing.n_jobs', 4)
        
        # Filter out subjects to skip
        subjects_to_skip = self.config.get('subjects_to_skip', [])
        subject_list = [s for s in subject_list if s not in subjects_to_skip]
        
        logger.info(f"Processing {len(subject_list)} subjects after filtering")
        
        if parallel and len(subject_list) > 1:
            # Parallel processing
            results = Parallel(n_jobs=n_jobs, verbose=10)(
                delayed(self._process_single_subject)(
                    subject_id, modality, input_dir, output_dir, overwrite
                )
                for subject_id in subject_list
            )
        else:
            # Sequential processing
            results = []
            for subject_id in subject_list:
                try:
                    result = self._process_single_subject(
                        subject_id, modality, input_dir, output_dir, overwrite
                    )
                    results.append(result)
                except Exception as e:
                    logger.error(f"Failed to process subject {subject_id}: {e}")
                    results.append({'subject_id': subject_id, 'error': str(e)})
        
        # Compile batch results
        batch_results = {
            'subjects': results,
            'total_processing_time': time.time() - start_time,
            'successful_subjects': len([r for r in results if 'error' not in r]),
            'failed_subjects': len([r for r in results if 'error' in r]),
            'modality': modality
        }
        
        # Save batch results
        if output_dir:
            batch_output_dir = Path(output_dir) / "batch_results"
            batch_output_dir.mkdir(parents=True, exist_ok=True)
            self._save_results(batch_results, batch_output_dir, "batch_results.json")
        
        logger.info(f"Batch processing completed: {batch_results['successful_subjects']} "
                   f"successful, {batch_results['failed_subjects']} failed")
        
        return batch_results
    
    def _process_single_subject(self, subject_id: str, modality: str,
                              input_dir: Optional[Union[str, Path]],
                              output_dir: Optional[Union[str, Path]],
                              overwrite: bool) -> Dict[str, Any]:
        """Helper function for processing a single subject."""
        try:
            return self.process_subject(subject_id, modality, input_dir, output_dir, overwrite)
        except Exception as e:
            logger.error(f"Error processing subject {subject_id}: {e}")
            return {'subject_id': subject_id, 'error': str(e)}
    
    def group_analysis(self, batch_results: Dict[str, Any],
                      output_dir: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
        """
        Perform group-level analysis on batch results.
        
        Args:
            batch_results: Results from batch processing
            output_dir: Output directory for group analysis
            
        Returns:
            Dictionary containing group analysis results
        """
        logger.info("Performing group analysis")
        
        # Extract successful subjects
        successful_results = [r for r in batch_results['subjects'] if 'error' not in r]
        
        if not successful_results:
            raise ValueError("No successful subjects found for group analysis")
        
        # Perform group statistics
        group_stats = self.statistics.group_analysis(successful_results)
        
        # Create group visualizations
        if output_dir:
            group_output_dir = Path(output_dir) / "group_analysis"
            group_output_dir.mkdir(parents=True, exist_ok=True)
            
            self.visualizer.create_group_plots(
                successful_results, group_stats, group_output_dir
            )
        
        group_results = {
            'group_statistics': group_stats,
            'n_subjects': len(successful_results),
            'subject_ids': [r['subject_id'] for r in successful_results]
        }
        
        return group_results
    
    def load_data(self, subject_id: str, modality: str = "MEG",
                 input_dir: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
        """
        Load and parse data for a subject without running full analysis.
        
        Args:
            subject_id: Subject identifier
            modality: Data modality
            input_dir: Input directory
            
        Returns:
            Dictionary containing parsed data
        """
        if input_dir is None:
            input_dir = Path(self.config.get('paths.raw_data')) / subject_id
        else:
            input_dir = Path(input_dir)
        
        # Find ASCII files
        asc_files = list(input_dir.glob("*.asc"))
        
        if not asc_files:
            # Try to convert EDF files first
            edf_files = list(input_dir.glob("*.edf"))
            if edf_files:
                logger.info(f"Converting EDF files for {subject_id}")
                for edf_file in edf_files:
                    self.converter.convert_file(edf_file, input_dir)
                asc_files = list(input_dir.glob("*.asc"))
        
        if not asc_files:
            raise FileNotFoundError(f"No ASCII files found for subject {subject_id}")
        
        # Parse data
        processed_data = {}
        for asc_file in asc_files:
            session_data = self.parser.process_data(asc_file, modality)
            session_name = asc_file.stem
            processed_data[session_name] = session_data
        
        return processed_data
    
    def _save_results(self, results: Dict[str, Any], 
                     output_dir: Union[str, Path],
                     filename: str = "analysis_results.json") -> None:
        """Save results to file."""
        import json
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Convert numpy arrays to lists for JSON serialization
        results_serializable = self._make_json_serializable(results)
        
        with open(output_dir / filename, 'w') as f:
            json.dump(results_serializable, f, indent=2, default=str)
        
        logger.info(f"Results saved to {output_dir / filename}")
    
    def _load_results(self, results_file: Union[str, Path]) -> Dict[str, Any]:
        """Load results from file."""
        import json
        
        with open(results_file, 'r') as f:
            results = json.load(f)
        
        return results
    
    def _make_json_serializable(self, obj: Any) -> Any:
        """Convert object to JSON serializable format."""
        if isinstance(obj, dict):
            return {k: self._make_json_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._make_json_serializable(item) for item in obj]
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif pd.isna(obj):
            return None
        else:
            return obj
    
    def get_pipeline_info(self) -> Dict[str, Any]:
        """Get information about the pipeline configuration."""
        return {
            'version': '1.0.0',
            'config': self.config.to_dict(),
            'components': {
                'converter': 'EDFConverter',
                'parser': 'DataParser',
                'analyzer': 'Analyzer',
                'quality_checker': 'QualityChecker',
                'visualizer': 'Visualizer',
                'statistics': 'Statistics'
            }
        } 