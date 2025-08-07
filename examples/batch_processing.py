#!/usr/bin/env python3
"""
Batch processing example for the eye-tracking analysis pipeline.

This example demonstrates how to:
1. Process multiple subjects in batch
2. Perform group-level analysis
3. Generate group statistics and visualizations
"""

import sys
from pathlib import Path

# Add the src directory to the Python path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from eye_tracking_pipeline import EyeTrackingPipeline


def main():
    """Main function demonstrating batch processing."""
    
    print("Eye-Tracking Analysis Pipeline - Batch Processing Example")
    print("=" * 55)
    
    # Initialize the pipeline
    print("1. Initializing pipeline...")
    pipeline = EyeTrackingPipeline()
    
    # Define subjects to process
    # In a real scenario, you would get this list from your data directory
    subject_list = ["SA001", "SA002", "SA003", "SA004", "SA005"]
    modality = "MEG"
    
    print(f"2. Processing {len(subject_list)} subjects...")
    
    try:
        # Process subjects in batch
        batch_results = pipeline.process_batch(
            subject_list=subject_list,
            modality=modality,
            output_dir="./results/batch_analysis",
            parallel=True,  # Use parallel processing
            n_jobs=4,       # Number of parallel jobs
            overwrite=False # Don't overwrite existing results
        )
        
        # Print batch processing summary
        print(f"\nBatch processing completed!")
        print(f"Total processing time: {batch_results['total_processing_time']:.2f} seconds")
        print(f"Successful subjects: {batch_results['successful_subjects']}")
        print(f"Failed subjects: {batch_results['failed_subjects']}")
        
        # List failed subjects
        if batch_results['failed_subjects'] > 0:
            print("\nFailed subjects:")
            for result in batch_results['subjects']:
                if 'error' in result:
                    print(f"  - {result['subject_id']}: {result['error']}")
        
        # Perform group analysis if we have successful subjects
        if batch_results['successful_subjects'] > 0:
            print(f"\n3. Performing group analysis...")
            
            group_results = pipeline.group_analysis(
                batch_results=batch_results,
                output_dir="./results/group_analysis"
            )
            
            print(f"Group analysis completed!")
            print(f"Number of subjects in group analysis: {group_results['n_subjects']}")
            
            # Print group statistics summary
            if 'group_statistics' in group_results:
                stats = group_results['group_statistics']
                
                print("\nGroup Statistics Summary:")
                print("Descriptive Statistics:")
                
                desc_stats = stats.get('descriptive_statistics', {})
                for metric_name, metric_stats in desc_stats.items():
                    if metric_stats['n'] > 0:
                        print(f"  {metric_name.replace('_', ' ').title()}:")
                        print(f"    - N: {metric_stats['n']}")
                        print(f"    - Mean ± SD: {metric_stats['mean']:.3f} ± {metric_stats['std']:.3f}")
                        print(f"    - Range: [{metric_stats['min']:.3f}, {metric_stats['max']:.3f}]")
                
                # Print correlation analysis
                if 'correlation_analysis' in stats:
                    corr_analysis = stats['correlation_analysis']
                    if corr_analysis.get('correlation_matrix') is not None:
                        print(f"\nCorrelation Analysis:")
                        print(f"  - Number of metrics: {len(corr_analysis.get('metric_names', []))}")
                        
                        # Show significant correlations
                        inferential_stats = stats.get('inferential_statistics', {})
                        correlations = inferential_stats.get('correlations', {})
                        
                        significant_correlations = []
                        for corr_name, corr_stats in correlations.items():
                            if corr_stats['pearson_p'] < 0.05:
                                significant_correlations.append({
                                    'name': corr_name,
                                    'r': corr_stats['pearson_r'],
                                    'p': corr_stats['pearson_p']
                                })
                        
                        if significant_correlations:
                            print(f"  - Significant correlations (p < 0.05):")
                            for corr in significant_correlations[:5]:  # Show first 5
                                print(f"    * {corr['name']}: r = {corr['r']:.3f}, p = {corr['p']:.3f}")
                        else:
                            print(f"  - No significant correlations found")
        
        print(f"\nResults saved to:")
        print(f"  - Individual results: ./results/batch_analysis")
        print(f"  - Group analysis: ./results/group_analysis")
        print(f"  - Group visualizations: ./results/group_analysis/group_analysis")
        
    except Exception as e:
        print(f"Error during batch processing: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n4. Example completed!")
    print("Check the results directories for detailed outputs")


def process_with_custom_config():
    """Example of using a custom configuration file."""
    
    print("\n" + "="*55)
    print("Custom Configuration Example")
    print("="*55)
    
    # Create a custom configuration
    custom_config = {
        'experiment': {
            'name': 'Custom_Experiment',
            'modalities': ['MEG', 'fMRI']
        },
        'analysis': {
            'sampling_frequency': 1000,  # Different sampling rate
            'fixation_window': 2.5,      # Different fixation window
            'pre_stim': 0.3,             # Different pre-stimulus time
            'post_stim': 2.5             # Different post-stimulus time
        },
        'quality_control': {
            'min_fixation_percent': 0.8,  # Stricter quality control
            'max_blink_rate': 0.05
        }
    }
    
    # Save custom configuration
    import yaml
    config_path = "./config/custom_experiment.yaml"
    Path(config_path).parent.mkdir(parents=True, exist_ok=True)
    
    with open(config_path, 'w') as f:
        yaml.dump(custom_config, f, default_flow_style=False, indent=2)
    
    print(f"Custom configuration saved to: {config_path}")
    
    # Initialize pipeline with custom config
    pipeline = EyeTrackingPipeline(config_path=config_path)
    
    print("Pipeline initialized with custom configuration")
    print("You can now use this pipeline with your custom settings")


if __name__ == "__main__":
    main()
    
    # Uncomment the line below to see the custom configuration example
    # process_with_custom_config() 