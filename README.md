
# Intelligent RF-Based Drone Detection and Signal Characterization for Counter-UAS Systems

**Project Status:** Ongoing Research  
**Programming Language:** Python  
**Research Domains:** RF Signal Processing | UAV Detection | Digital Signal Processing | Machine Learning

## 1. Overview

This project explores RF signal processing techniques for detecting and characterizing wireless signals potentially associated with Unmanned Aerial Vehicles (UAVs).

The research focuses on analyzing complex In-phase and Quadrature (I/Q) samples, identifying frequency regions of interest, extracting signal characteristics, and exploring machine learning approaches for RF signal analysis.

The broader objective is to investigate how signal processing and intelligent classification techniques can contribute to RF-based drone detection and counter-UAS research.

## 2. Research Objectives

- Analyze complex I/Q signals obtained from RF datasets.
- Study spectral characteristics of wireless communication signals.
- Develop adaptive frequency-region detection techniques.
- Group nearby detected frequency regions.
- Extract numerical features from detected signal regions.
- Explore machine learning approaches for signal classification.
- Investigate protocol identification and RF fingerprinting challenges.

## 3. System Architecture and Processing Pipeline

The current integrated pipeline consists of the following stages:

| Stage | Description |
|---|---|
| Stage 2 | I/Q preprocessing with optional DC correction |
| Stage 3 | Spectrum extraction and characterization |
| Stage 4 | Adaptive RF signal-region detection |
| Stage 5 | Feature extraction |
| Stage 5.5 | Frequency-region grouping with circular Nyquist handling |

The pipeline is orchestrated through `main.py`.

Dataset registration and execution tracking are managed through `storage_manager.py`.

Exploratory machine learning experiments are maintained separately from the integrated processing pipeline.



## 4. System Architecture

The following diagram illustrates the current integrated RF signal-processing workflow.

```mermaid
flowchart TD
    A["Complex I/Q Signal Input (.npy)"]
    B["main.py - Pipeline Orchestration"]
    C["Stage 2: I/Q Preprocessing"]
    D["Stage 3: Spectrum Extraction"]
    E["Stage 4: Adaptive Signal Detection"]
    F["Stage 5: Feature Extraction"]
    G["Stage 5.5: Frequency Region Grouping"]
    H["Processed I/Q Data"]
    I["Spectrum Data"]
    J["Detected Signal Regions"]
    K["Extracted Signal Features"]
    L["Grouped Frequency Regions"]
    M["Execution Tracking and Dataset Registration"]

    A --> B
    B --> C
    C --> H
    H --> D
    D --> I
    I --> E
    E --> J
    J --> F
    I --> F
    F --> K
    K --> G
    G --> L
    B -.-> M
```

## 5. Repository Structure

```text
rf-drone-detection/
│
├── main.py
├── storage_manager.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── preprocessing/
│   └── preprocess_iq.py
│
└── processing/
    ├── spectrum_extraction.py
    ├── signal_detection_v2.py
    ├── feature_extraction.py
    └── region_grouping.py
```

## 6. Technologies and Tools

- Python 3.12
- NumPy
- Matplotlib
- Digital Signal Processing (DSP)
- RF Spectrum Analysis
- Adaptive Signal Detection
- Feature Extraction
- Machine Learning (exploratory)

## 7. Installation

Clone the repository:

```bash
git clone https://github.com/chetnachowdaryk/rf-drone-detection.git
cd rf-drone-detection
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

## 8. Input Data Requirements

The integrated pipeline accepts complex I/Q signal data stored in NumPy `.npy` format.

Required input information:

- Path to the I/Q data file.
- Sampling rate in samples per second.

Private datasets and raw I/Q recordings are not included in this repository.

## 9. Running the Pipeline

Example execution:

```bash
python main.py --input path/to/your_signal.npy --sample-rate 100000000
```

To enable DC correction:

```bash
python main.py --input path/to/your_signal.npy --sample-rate 100000000 --remove-dc
```

Replace the example file path and sampling rate with values appropriate for your dataset.

To view available command-line options:

```bash
python main.py --help
```

## 10. Current Research Progress

The ongoing implementation and experiments include:

- Processing real-world RF I/Q datasets.
- Developing adaptive signal-detection methods.
- Implementing frequency-region grouping.
- Extracting signal-level features.
- Exploring unsupervised machine learning and anomaly analysis.
- Investigating dataset-label and protocol-verification limitations.

## 11. Research Challenges and Limitations

Reliable drone identification requires suitable ground-truth labels and verified communication-protocol information.

Dataset names alone cannot establish the exact communication protocol. Therefore, protocol-level identification and transmitter-specific RF fingerprinting remain open research tasks.

The current implementation is an experimental signal-analysis pipeline and is not a validated operational counter-UAS detector.

No final detection accuracy or real-world operational performance is claimed.

## 12. Future Work

- Improve adaptive signal detection.
- Evaluate feature robustness under different signal conditions.
- Investigate drone versus non-drone classification.
- Explore protocol identification using verified labels.
- Study RF fingerprinting and generalization across transmitters.
- Evaluate classification models using appropriate validation strategies.
- Investigate the potential of intelligent signal analysis for counter-UAS applications.

## 13. Research Note

This is an ongoing academic research project. The implementation, experiments, and evaluation are being developed progressively.

The repository will be updated as the research advances.

- Investigate RF fingerprinting and generalization across transmitters.


