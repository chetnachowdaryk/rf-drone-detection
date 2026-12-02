import argparse
import subprocess
import sys
from pathlib import Path

from storage_manager import (
    register_dataset,
    create_execution,
    mark_stage_complete,
    finish_execution,
    fail_execution,
    save_json,
)

PROJECT_DIR = Path(__file__).resolve().parent

PREPROCESS_SCRIPT = PROJECT_DIR / "preprocessing" / "preprocess_iq.py"
SPECTRUM_SCRIPT = PROJECT_DIR / "processing" / "spectrum_extraction.py"
DETECTION_SCRIPT = PROJECT_DIR / "processing" / "signal_detection_v2.py"
FEATURE_SCRIPT = PROJECT_DIR / "processing" / "feature_extraction.py"
GROUPING_SCRIPT = PROJECT_DIR / "processing" / "region_grouping.py"


def run_command(command, stage_name):
    print("\n" + "=" * 65)
    print(f"RUNNING: {stage_name}")
    print("=" * 65)

    print(
        "Command:",
        " ".join(
            f'"{part}"' if " " in str(part) else str(part)
            for part in command
        )
    )

    subprocess.run(command, cwd=PROJECT_DIR, check=True)


def main():
    parser = argparse.ArgumentParser(
        description="RF Drone Detection - integrated session pipeline"
    )

    parser.add_argument("--input", help="Path to a complex I/Q .npy file")

    parser.add_argument(
        "--sample-rate",
        type=float,
        help="Sampling rate in samples per second"
    )

    parser.add_argument(
        "--remove-dc",
        action="store_true",
        help="Apply complex DC correction during preprocessing"
    )

    args = parser.parse_args()

    input_text = (
        args.input
        or input("Enter path to complex I/Q .npy file: ").strip().strip('"')
    )

    input_file = Path(input_text)

    if not input_file.is_absolute():
        input_file = (PROJECT_DIR / input_file).resolve()
    else:
        input_file = input_file.resolve()

    if not input_file.is_file():
        raise FileNotFoundError(f"Input file does not exist: {input_file}")

    if input_file.suffix.lower() != ".npy":
        raise ValueError(
            "This version accepts complex I/Q .npy files. "
            "Convert raw .bin data to .npy first."
        )

    sample_rate = args.sample_rate

    if sample_rate is None:
        sample_rate = float(
            input("Enter sample rate in samples/second: ")
        )

    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive.")

    settings = {
        "sample_rate_hz": sample_rate,
        "remove_dc": bool(args.remove_dc),
        "pipeline_version": "session_pipeline_2.0",
        "detection_version": "2.0",
        "region_grouping": True,
    }

    dataset_info = register_dataset(input_file)

    run_id, run_dir = create_execution(
        dataset_info,
        input_file,
        settings
    )

    dataset_id = dataset_info["dataset_id"]

    print("\nDATASET REGISTRATION")
    print(f"Dataset ID: {dataset_id}")
    print(f"Dataset version: v{dataset_info['version']}")
    print(f"New dataset: {dataset_info['is_new_dataset']}")
    print(f"New version: {dataset_info['is_new_version']}")
    print(f"Identical data already known: {dataset_info['is_duplicate']}")
    print(f"Execution ID: {run_id}")
    print(f"Execution folder: {run_dir}")

    current_stage = "initialization"

    try:
        # Stage 2: preprocessing
        current_stage = "stage_2_preprocessing"

        preprocessing_dir = run_dir / "preprocessing"

        command = [
            sys.executable,
            str(PREPROCESS_SCRIPT),
            "--input",
            str(input_file),
            "--output-dir",
            str(preprocessing_dir),
        ]

        if args.remove_dc:
            command.append("--remove-dc")

        run_command(command, current_stage)
        mark_stage_complete(run_dir, current_stage)

        processed_file = preprocessing_dir / "processed_iq.npy"

        if not processed_file.is_file():
            raise FileNotFoundError(
                "Stage 2 did not create processed_iq.npy"
            )

        # Stage 3: spectrum extraction
        current_stage = "stage_3_spectrum_extraction"

        spectrum_dir = run_dir / "spectrum"

        run_command(
            [
                sys.executable,
                str(SPECTRUM_SCRIPT),
                "--input",
                str(processed_file),
                "--sample-rate",
                str(sample_rate),
                "--output-dir",
                str(spectrum_dir),
            ],
            current_stage
        )

        mark_stage_complete(run_dir, current_stage)

        spectrum_file = spectrum_dir / "spectrum.npz"

        if not spectrum_file.is_file():
            raise FileNotFoundError(
                "Stage 3 did not create spectrum.npz"
            )

        # Stage 4: Detection V2
        current_stage = "stage_4_signal_detection_v2"

        detection_dir = run_dir / "detection"

        run_command(
            [
                sys.executable,
                str(DETECTION_SCRIPT),
                "--input",
                str(spectrum_file),
                "--output-dir",
                str(detection_dir),
            ],
            current_stage
        )

        mark_stage_complete(run_dir, current_stage)

        detection_file = detection_dir / "detections.json"

        if not detection_file.is_file():
            raise FileNotFoundError(
                "Stage 4 did not create detections.json"
            )

        # Stage 5: feature extraction
        current_stage = "stage_5_feature_extraction"

        feature_dir = run_dir / "features"

        run_command(
            [
                sys.executable,
                str(FEATURE_SCRIPT),
                "--detection",
                str(detection_file),
                "--spectrum",
                str(spectrum_file),
                "--output-dir",
                str(feature_dir),
            ],
            current_stage
        )

        mark_stage_complete(run_dir, current_stage)

        feature_file = feature_dir / "features.json"

        if not feature_file.is_file():
            raise FileNotFoundError(
                "Stage 5 did not create features.json"
            )

        # Stage 5.5: candidate region grouping
        current_stage = "stage_5_5_region_grouping"

        grouping_dir = run_dir / "grouping"

        run_command(
            [
                sys.executable,
                str(GROUPING_SCRIPT),
                "--input",
                str(feature_file),
                "--output-dir",
                str(grouping_dir),
                "--sample-rate",
                str(sample_rate),
            ],
            current_stage
        )

        mark_stage_complete(run_dir, current_stage)

        groups_file = grouping_dir / "groups.json"
        grouping_summary_file = grouping_dir / "grouping_summary.json"

        if not groups_file.is_file():
            raise FileNotFoundError(
                "Stage 5.5 did not create groups.json"
            )

        if not grouping_summary_file.is_file():
            raise FileNotFoundError(
                "Stage 5.5 did not create grouping_summary.json"
            )

        # Save execution summary
        summary = {
            "dataset_id": dataset_id,
            "dataset_version": dataset_info["version"],
            "execution_id": run_id,
            "input_file": str(input_file),
            "sample_rate_hz": sample_rate,
            "pipeline_version": "session_pipeline_2.0",
            "status": "completed",
            "completed_stages": [
                "stage_2_preprocessing",
                "stage_3_spectrum_extraction",
                "stage_4_signal_detection_v2",
                "stage_5_feature_extraction",
                "stage_5_5_region_grouping",
            ],
            "result_files": {
                "processed_iq": str(processed_file),
                "spectrum": str(spectrum_file),
                "detection": str(detection_file),
                "features": str(feature_file),
                "groups": str(groups_file),
                "grouping_summary": str(grouping_summary_file),
                "spectrum_plot": str(spectrum_dir / "spectrum.png"),
                "detection_plot": str(
                    detection_dir / "detection_plot.png"
                ),
            },
        }

        save_json(run_dir / "session_summary.json", summary)

        finish_execution(run_dir, dataset_id)

        print("\n" + "=" * 65)
        print("INTEGRATED PIPELINE COMPLETED SUCCESSFULLY")
        print("=" * 65)
        print(f"Dataset: {dataset_id} (v{dataset_info['version']})")
        print(f"Execution: {run_id}")
        print(f"Results: {run_dir}")

    except Exception as exc:
        fail_execution(
            run_dir,
            current_stage,
            repr(exc)
        )

        print(f"\nPipeline failed during {current_stage}: {exc}")
        print(f"Execution record retained at: {run_dir}")

        raise


if __name__ == "__main__":
    main()
