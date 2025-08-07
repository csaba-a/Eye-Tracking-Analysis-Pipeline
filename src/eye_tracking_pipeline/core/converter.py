"""
EDF to ASCII converter for EyeLink data files.
"""

import os
import subprocess
import warnings
import logging
from pathlib import Path
from typing import List, Optional, Union, Dict, Any
from tqdm import tqdm

logger = logging.getLogger(__name__)


class EDFConverter:
    """
    Converts EyeLink EDF files to ASCII format for analysis.
    """
    
    def __init__(self, edf2asc_path: Optional[Union[str, Path]] = None):
        """
        Initialize EDF converter.
        
        Args:
            edf2asc_path: Path to edf2asc.exe. If None, looks in bin/ directory.
        """
        if edf2asc_path is None:
            # Look for edf2asc.exe in the bin directory
            bin_dir = Path(__file__).parent.parent.parent.parent / "bin"
            edf2asc_path = bin_dir / "edf2asc.exe"
        
        self.edf2asc_path = Path(edf2asc_path)
        
        if not self.edf2asc_path.exists():
            raise FileNotFoundError(f"EDF2ASC converter not found at {self.edf2asc_path}")
        
        logger.info(f"EDF converter initialized with: {self.edf2asc_path}")
    
    def convert_file(self, edf_path: Union[str, Path], 
                    output_dir: Optional[Union[str, Path]] = None,
                    overwrite: bool = False) -> Path:
        """
        Convert a single EDF file to ASCII format.
        
        Args:
            edf_path: Path to EDF file
            output_dir: Output directory (if None, uses same directory as EDF)
            overwrite: Whether to overwrite existing ASCII files
            
        Returns:
            Path to the converted ASCII file
        """
        edf_path = Path(edf_path)
        
        if not edf_path.exists():
            raise FileNotFoundError(f"EDF file not found: {edf_path}")
        
        if output_dir is None:
            output_dir = edf_path.parent
        else:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
        
        # Generate ASCII filename
        asc_filename = edf_path.stem + ".asc"
        asc_path = output_dir / asc_filename
        
        # Check if ASCII file already exists
        if asc_path.exists() and not overwrite:
            logger.warning(f"ASCII file already exists: {asc_path}")
            return asc_path
        
        try:
            # Run EDF2ASC conversion
            cmd = [str(self.edf2asc_path), "-p", str(output_dir), str(edf_path)]
            
            logger.info(f"Converting {edf_path.name} to ASCII...")
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            
            if asc_path.exists():
                logger.info(f"Successfully converted to: {asc_path}")
                return asc_path
            else:
                raise RuntimeError(f"Conversion failed: ASCII file not created")
                
        except subprocess.CalledProcessError as e:
            logger.error(f"EDF2ASC conversion failed: {e}")
            logger.error(f"STDOUT: {e.stdout}")
            logger.error(f"STDERR: {e.stderr}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error during conversion: {e}")
            raise
    
    def convert_batch(self, input_dir: Union[str, Path],
                     subject_patterns: Optional[List[str]] = None,
                     output_dir: Optional[Union[str, Path]] = None,
                     overwrite: bool = False,
                     show_progress: bool = True) -> List[Path]:
        """
        Convert multiple EDF files in batch.
        
        Args:
            input_dir: Directory containing EDF files
            subject_patterns: List of subject patterns to process (if None, processes all)
            output_dir: Output directory (if None, uses same directory as EDF files)
            overwrite: Whether to overwrite existing ASCII files
            show_progress: Whether to show progress bar
            
        Returns:
            List of paths to converted ASCII files
        """
        input_dir = Path(input_dir)
        
        if not input_dir.exists():
            raise FileNotFoundError(f"Input directory not found: {input_dir}")
        
        # Find EDF files
        edf_files = list(input_dir.glob("*.edf"))
        
        if subject_patterns:
            # Filter by subject patterns
            filtered_files = []
            for pattern in subject_patterns:
                filtered_files.extend([f for f in edf_files if pattern in f.name])
            edf_files = filtered_files
        
        if not edf_files:
            logger.warning(f"No EDF files found in {input_dir}")
            return []
        
        logger.info(f"Found {len(edf_files)} EDF files to convert")
        
        converted_files = []
        
        # Process files with progress bar
        iterator = tqdm(edf_files, desc="Converting EDF files") if show_progress else edf_files
        
        for edf_file in iterator:
            try:
                asc_file = self.convert_file(edf_file, output_dir, overwrite)
                converted_files.append(asc_file)
            except Exception as e:
                logger.error(f"Failed to convert {edf_file.name}: {e}")
                continue
        
        logger.info(f"Successfully converted {len(converted_files)} out of {len(edf_files)} files")
        return converted_files
    
    def convert_subject_folders(self, parent_dir: Union[str, Path],
                              subject_names: List[str],
                              output_dir: Optional[Union[str, Path]] = None,
                              overwrite: bool = False) -> Dict[str, List[Path]]:
        """
        Convert EDF files from multiple subject folders.
        
        Args:
            parent_dir: Parent directory containing subject folders
            subject_names: List of subject names/folders to process
            output_dir: Output directory (if None, uses same directory as EDF files)
            overwrite: Whether to overwrite existing ASCII files
            
        Returns:
            Dictionary mapping subject names to lists of converted file paths
        """
        parent_dir = Path(parent_dir)
        results = {}
        
        for subject in subject_names:
            subject_dir = parent_dir / subject
            
            if not subject_dir.exists():
                logger.warning(f"Subject directory not found: {subject_dir}")
                continue
            
            logger.info(f"Processing subject: {subject}")
            
            try:
                converted_files = self.convert_batch(
                    subject_dir, 
                    output_dir=output_dir / subject if output_dir else None,
                    overwrite=overwrite,
                    show_progress=False
                )
                results[subject] = converted_files
                
            except Exception as e:
                logger.error(f"Failed to process subject {subject}: {e}")
                results[subject] = []
        
        return results
    
    def validate_conversion(self, edf_path: Union[str, Path], 
                          asc_path: Union[str, Path]) -> bool:
        """
        Validate that EDF to ASCII conversion was successful.
        
        Args:
            edf_path: Path to original EDF file
            asc_path: Path to converted ASCII file
            
        Returns:
            True if conversion appears successful
        """
        edf_path = Path(edf_path)
        asc_path = Path(asc_path)
        
        if not asc_path.exists():
            return False
        
        # Check file size
        if asc_path.stat().st_size == 0:
            logger.warning(f"ASCII file is empty: {asc_path}")
            return False
        
        # Check if ASCII file contains expected content
        try:
            with open(asc_path, 'r', encoding='utf-8') as f:
                first_line = f.readline().strip()
                
            # ASCII files should start with header information
            if not first_line or first_line.startswith('**'):
                logger.warning(f"ASCII file may be corrupted: {asc_path}")
                return False
                
        except Exception as e:
            logger.error(f"Error reading ASCII file {asc_path}: {e}")
            return False
        
        return True
    
    def get_conversion_info(self, edf_path: Union[str, Path]) -> Dict[str, Any]:
        """
        Get information about EDF file before conversion.
        
        Args:
            edf_path: Path to EDF file
            
        Returns:
            Dictionary with file information
        """
        edf_path = Path(edf_path)
        
        if not edf_path.exists():
            raise FileNotFoundError(f"EDF file not found: {edf_path}")
        
        info = {
            'filename': edf_path.name,
            'size_mb': edf_path.stat().st_size / (1024 * 1024),
            'modified': edf_path.stat().st_mtime,
            'exists': True
        }
        
        return info


def convert_edf_files(edf_files: List[Union[str, Path]],
                     output_dir: Optional[Union[str, Path]] = None,
                     edf2asc_path: Optional[Union[str, Path]] = None,
                     overwrite: bool = False) -> List[Path]:
    """
    Convenience function to convert multiple EDF files.
    
    Args:
        edf_files: List of EDF file paths
        output_dir: Output directory
        edf2asc_path: Path to edf2asc.exe
        overwrite: Whether to overwrite existing files
        
    Returns:
        List of converted ASCII file paths
    """
    converter = EDFConverter(edf2asc_path)
    converted_files = []
    
    for edf_file in edf_files:
        try:
            asc_file = converter.convert_file(edf_file, output_dir, overwrite)
            converted_files.append(asc_file)
        except Exception as e:
            logger.error(f"Failed to convert {edf_file}: {e}")
    
    return converted_files 