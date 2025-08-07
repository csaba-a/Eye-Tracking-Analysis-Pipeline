# Eye-Tracking Analysis Pipeline

A comprehensive, industry-level pipeline for analyzing eye-tracking data from EyeLink 1000 Plus systems. This pipeline is designed for multi-site projects and supports multiple modalities (MEG, fMRI, ECoG).

## Features

- **Multi-site support**: Designed for collaborative, multi-center studies
- **Comprehensive analysis**: Fixation, saccade, blink, and pupil analysis
- **Quality control**: Automated data quality assessment
- **Visualization**: Advanced plotting and statistical visualization
- **Batch processing**: Efficient processing of multiple subjects
- **Configurable**: YAML-based configuration management
- **Modular design**: Clean, maintainable code structure

## Installation

### Prerequisites

- Python 3.8+
- EyeLink EDF2ASC converter (included in `bin/` directory)

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd eye-tracking-analysis
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Verify installation:
```bash
python -c "import eye_tracking_pipeline; print('Installation successful!')"
```

## Quick Start

### Basic Usage

```python
from eye_tracking_pipeline import EyeTrackingPipeline

# Initialize pipeline
pipeline = EyeTrackingPipeline(config_path="config/default.yaml")

# Process a single subject
pipeline.process_subject("SUBJECT01", modality="MEG")

# Process multiple subjects
pipeline.process_batch(subject_list=["SUBJECT01", "SUBJECT02"], modality="MEG")
```

### Configuration

Create a configuration file (`config/my_experiment.yaml`):

```yaml
# Experiment parameters
experiment:
  name: "MultiSite_EyeTracking"
  modalities: ["MEG", "fMRI", "ECoG"]
  
# Data paths
paths:
  raw_data: "/path/to/raw/data"
  processed_data: "/path/to/processed/data"
  output: "/path/to/output"
  
# Analysis parameters
analysis:
  sampling_frequency: 500
  fixation_window: 3.0  # degrees
  picture_size: 2.0     # degrees
  pre_stim: 0.5         # seconds
  post_stim: 3.0        # seconds
  
# Quality control
quality_control:
  min_fixation_percent: 0.7
  max_blink_rate: 0.1
  min_trial_count: 50
```

## Pipeline Components

### 1. Data Conversion (`converter.py`)
- Converts EDF files to ASCII format
- Batch processing support
- Error handling and logging

### 2. Data Parsing (`parser.py`)
- Parses EyeLink ASCII files
- Extracts gaze, pupil, and event data
- Handles missing data and artifacts

### 3. Quality Control (`quality_control.py`)
- Assesses data quality metrics
- Identifies problematic subjects/trials
- Generates quality reports

### 4. Analysis (`analyzer.py`)
- Fixation analysis and density mapping
- Saccade detection and analysis
- Blink detection and correction
- Pupil size analysis

### 5. Visualization (`visualization.py`)
- Heat maps and gaze plots
- Statistical visualizations
- Publication-ready figures

### 6. Statistics (`statistics.py`)
- Statistical analysis and testing
- Group-level comparisons
- Effect size calculations

## File Structure

```
eye_tracking_analysis/
├── README.md
├── requirements.txt
├── setup.py
├── config/
│   ├── default.yaml
│   └── experiment_templates/
├── src/
│   └── eye_tracking_pipeline/
│       ├── __init__.py
│       ├── core/
│       │   ├── __init__.py
│       │   ├── pipeline.py
│       │   ├── converter.py
│       │   ├── parser.py
│       │   ├── analyzer.py
│       │   ├── quality_control.py
│       │   ├── visualization.py
│       │   └── statistics.py
│       ├── utils/
│       │   ├── __init__.py
│       │   ├── config.py
│       │   ├── helpers.py
│       │   └── plotting.py
│       └── data/
│           ├── __init__.py
│           └── structures.py
├── tests/
│   ├── __init__.py
│   ├── test_pipeline.py
│   ├── test_analyzer.py
│   └── test_quality_control.py
├── examples/
│   ├── basic_usage.py
│   ├── batch_processing.py
│   └── custom_analysis.py
├── docs/
│   ├── api.md
│   ├── tutorials.md
│   └── troubleshooting.md
└── bin/
    ├── edf2asc.exe
    └── edfapi.dll
```

## Usage Examples

### Example 1: Basic Analysis

```python
from eye_tracking_pipeline import EyeTrackingPipeline

# Initialize with default configuration
pipeline = EyeTrackingPipeline()

# Process a single subject
results = pipeline.process_subject(
    subject_id="SUBJECT01",
    modality="MEG",
    output_dir="./results"
)

# Access results
print(f"Fixation analysis: {results.fixation_metrics}")
print(f"Quality metrics: {results.quality_metrics}")
```

### Example 2: Batch Processing

```python
from eye_tracking_pipeline import EyeTrackingPipeline

# Initialize pipeline
pipeline = EyeTrackingPipeline(config_path="config/experiment.yaml")

# Process multiple subjects
subjects = ["SUBJECT01", "SUBJECT02", "SUBJECT03", "SUBJECT04"]
results = pipeline.process_batch(
    subject_list=subjects,
    modality="MEG",
    parallel=True,
    n_jobs=4
)

# Generate group-level analysis
group_results = pipeline.group_analysis(results)
```

### Example 3: Custom Analysis

```python
from eye_tracking_pipeline import EyeTrackingPipeline
from eye_tracking_pipeline.core.analyzer import FixationAnalyzer

# Initialize pipeline
pipeline = EyeTrackingPipeline()

# Load data
data = pipeline.load_data("SUBJECT01", "MEG")

# Custom fixation analysis
analyzer = FixationAnalyzer(data, pipeline.config)
custom_results = analyzer.analyze_fixations(
    window_size=2.0,
    min_duration=0.1
)
```

## Configuration Reference

### Experiment Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `sampling_frequency` | Eye tracker sampling rate (Hz) | 500 |
| `fixation_window` | Fixation acceptance window (degrees) | 3.0 |
| `picture_size` | Stimulus size (degrees) | 2.0 |
| `pre_stim` | Pre-stimulus time (seconds) | 0.5 |
| `post_stim` | Post-stimulus time (seconds) | 3.0 |

### Quality Control Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `min_fixation_percent` | Minimum fixation percentage | 0.7 |
| `max_blink_rate` | Maximum acceptable blink rate | 0.1 |
| `min_trial_count` | Minimum number of valid trials | 50 |
| `max_missing_data` | Maximum missing data percentage | 0.2 |

## Output Structure

The pipeline generates the following outputs:

```
results/
├── subject_SUBJECT01/
│   ├── raw_data/
│   │   ├── gaze_data.csv
│   │   ├── pupil_data.csv
│   │   └── events.csv
│   ├── processed_data/
│   │   ├── fixations.csv
│   │   ├── saccades.csv
│   │   └── blinks.csv
│   ├── analysis/
│   │   ├── fixation_metrics.json
│   │   ├── saccade_metrics.json
│   │   └── pupil_metrics.json
│   ├── quality_control/
│   │   ├── quality_report.html
│   │   └── quality_metrics.json
│   └── figures/
│       ├── gaze_heatmap.png
│       ├── fixation_density.png
│       └── pupil_traces.png
├── group_analysis/
│   ├── group_statistics.json
│   ├── group_comparisons.html
│   └── group_figures/
└── logs/
    ├── processing.log
    └── errors.log
```

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## Testing

Run the test suite:

```bash
pytest tests/
```

Run with coverage:

```bash
pytest tests/ --cov=eye_tracking_pipeline --cov-report=html
```

## Troubleshooting

### Common Issues

1. **EDF2ASC conversion fails**
   - Ensure `edf2asc.exe` is in the `bin/` directory
   - Check file permissions
   - Verify EDF file integrity

2. **Memory errors during batch processing**
   - Reduce `n_jobs` parameter
   - Process subjects in smaller batches
   - Increase system memory

3. **Quality control failures**
   - Check data quality parameters in config
   - Review individual subject data
   - Adjust quality thresholds

### Getting Help

- Check the [documentation](docs/)
- Review [troubleshooting guide](docs/troubleshooting.md)
- Open an issue on GitHub
- Contact the development team

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation

If you use this pipeline in your research, please cite:

```bibtex
@software{eye_tracking_pipeline,
  title={Eye-Tracking Analysis Pipeline},
  author={Csaba Kozma},
  year={2021},
  url={https://github.com/your-repo/eye-tracking-analysis}
}
```

## Acknowledgments

- Multi-site project teams
- EyeLink support team
- Open-source community contributors
