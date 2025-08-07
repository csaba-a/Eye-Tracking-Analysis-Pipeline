#!/usr/bin/env python3
"""
Basic usage example for the eye-tracking analysis pipeline.

This example demonstrates how to:
1. Initialize the pipeline
2. Process a single subject
3. Access and visualize results
"""

import sys
from pathlib import Path

# Add the src directory to the Python path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from eye_tracking_pipeline import EyeTrackingPipeline


def main():
    """Main function demonstrating basic pipeline usage."""
    
    print("Eye-Tracking Analysis Pipeline - Basic Usage Example")
    print("=" * 50)
    
    # Initialize the pipeline with default configuration
    print("1. Initializing pipeline...")
    pipeline = EyeTrackingPipeline()
    
    # Get pipeline information
    info = pipeline.get_pipeline_info()
    print(f"Pipeline version: {info['version']}")
    print(f"Configuration loaded: {info['config']['experiment']['name']}")
    
    # Example: Process a single subject
    # Note: This requires actual EDF files in the data directory
    subject_id = "SA001"
    modality = "MEG"
    
    print(f"\n2. Processing subject {subject_id}...")
    
    try:
        # Process the subject
        results = pipeline.process_subject(
            subject_id=subject_id,
            modality=modality,
            output_dir=f"./results/{subject_id}"
        )
        
        # Access results
        print(f"Processing completed in {results['processing_time']:.2f} seconds")
        
        # Print quality metrics
        if 'quality_results' in results:
            for session_name, quality in results['quality_results'].items():
                overall_quality = quality['overall_quality']
                print(f"Session {session_name}: Quality score = {overall_quality['score']:.2f} ({overall_quality['quality_level']})")
        
        # Print analysis summary
        if 'analysis_results' in results:
            for session_name, analysis in results['analysis_results'].items():
                print(f"\nSession {session_name} Analysis:")
                
                # Fixation analysis
                if 'fixation_analysis' in analysis:
                    fixation_metrics = analysis['fixation_analysis']['fixation_metrics']
                    print(f"  - Mean distance from center: {fixation_metrics['mean_distance_from_center']:.2f} pixels")
                    print(f"  - Fixation percentage: {fixation_metrics['percent_within_fixation_window']*100:.1f}%")
                
                # Saccade analysis
                if 'saccade_analysis' in analysis:
                    saccade_metrics = analysis['saccade_analysis']['saccade_metrics']
                    print(f"  - Number of saccades: {saccade_metrics['n_saccades']}")
                    print(f"  - Mean saccade duration: {saccade_metrics['mean_duration']:.3f} seconds")
                
                # Pupil analysis
                if 'pupil_analysis' in analysis:
                    pupil_metrics = analysis['pupil_analysis']['pupil_metrics']
                    print(f"  - Pupil response amplitude: {pupil_metrics['response_amplitude']:.3f}")
                    print(f"  - Peak time: {pupil_metrics['peak_time']:.3f} seconds")
        
        print(f"\nResults saved to: ./results/{subject_id}")
        print("Check the figures/ directory for visualizations")
        
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Make sure you have EDF files in the data directory")
        print("You can use the provided sample data or your own EDF files")
    
    except Exception as e:
        print(f"Error processing subject: {e}")
    
    print("\n3. Example completed!")
    print("For more examples, see:")
    print("- examples/batch_processing.py")
    print("- examples/custom_analysis.py")


if __name__ == "__main__":
    main() 