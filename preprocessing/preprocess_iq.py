import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw_iq"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed_iq"


def load_iq_file(file_path):
    """Load and validate a complex I/Q NumPy array."""
    path = Path(file_path)
    iq = np.load(path, allow_pickle=False)

    if not isinstance(iq, np.ndarray):
        raise ValueError("Input is not a NumPy array.")
    if iq.ndim != 1 or iq.size == 0:
        raise ValueError("I/Q data must be a non-empty 1D array.")
    if not np.iscomplexobj(iq):
        raise ValueError("Input data must contain complex I/Q samples.")
    if not np.isfinite(iq).all():
        raise ValueError("I/Q data contains NaN or infinite values.")

    return iq.astype(np.complex64, copy=True)


def calculate_statistics(iq):
    power = float(np.mean(np.abs(iq) ** 2))
    return {
        "sample_count": int(iq.size),
        "data_type": str(iq.dtype),
        "mean_I": float(np.mean(iq.real)),
        "mean_Q": float(np.mean(iq.imag)),
        "mean_amplitude": float(np.mean(np.abs(iq))),
        "peak_amplitude": float(np.max(np.abs(iq))),
        "mean_power": power,
        "rms_amplitude": float(np.sqrt(power)),
    }


def preprocess_iq(iq, remove_dc=False):
    original_statistics = calculate_statistics(iq)
    dc_estimate = np.mean(iq)
    processed_iq = iq - dc_estimate if remove_dc else iq.copy()
    processed_iq = processed_iq.astype(np.complex64)
    processed_statistics = calculate_statistics(processed_iq)
    return processed_iq, original_statistics, processed_statistics, dc_estimate


def save_results(iq, input_file, original_stats, processed_stats,
                 dc_estimate, remove_dc, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Stable names are safe because each execution has its own folder.
    output_file = output_dir / "processed_iq.npy"
    metadata_file = output_dir / "preprocessing_metadata.json"

    np.save(output_file, iq)

    metadata = {
        "processing_time_utc": datetime.now(timezone.utc).isoformat(),
        "input_file": str(Path(input_file).resolve()),
        "output_file": str(output_file.resolve()),
        "processing_stage": "Stage 2 - I/Q Preprocessing",
        "dc_correction_applied": bool(remove_dc),
        "estimated_dc_I": float(dc_estimate.real),
        "estimated_dc_Q": float(dc_estimate.imag),
        "original_statistics": original_stats,
        "processed_statistics": processed_stats,
    }
    with open(metadata_file, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4, allow_nan=False)

    saved_iq = np.load(output_file, allow_pickle=False)
    if not np.array_equal(saved_iq, iq):
        raise IOError("Saved data verification failed.")

    print("Saved-data verification: PASSED")
    print(f"Processed data: {output_file}")
    print(f"Metadata: {metadata_file}")
    return output_file


def main():
    parser = argparse.ArgumentParser(description="Stage 2: I/Q preprocessing")
    parser.add_argument("--input", required=True, help="Input complex I/Q .npy")
    parser.add_argument("--output-dir", required=True, help="Execution preprocessing folder")
    parser.add_argument("--remove-dc", action="store_true")
    args = parser.parse_args()

    input_file = Path(args.input).resolve()
    if not input_file.is_file():
        raise FileNotFoundError(input_file)

    print("=" * 55)
    print("STAGE 2: I/Q DATA PREPROCESSING")
    print("=" * 55)
    print(f"Input file: {input_file}")

    iq = load_iq_file(input_file)
    print("Input validation: PASSED")

    processed_iq, original_stats, processed_stats, dc_estimate = preprocess_iq(
        iq, remove_dc=args.remove_dc
    )

    print("\nOriginal statistics:")
    print(json.dumps(original_stats, indent=4))
    print(f"\nEstimated DC: I={dc_estimate.real:.8f}, Q={dc_estimate.imag:.8f}")
    print("\nProcessed statistics:")
    print(json.dumps(processed_stats, indent=4))
    print("DC correction:", "APPLIED" if args.remove_dc else "NOT APPLIED")

    save_results(
        processed_iq, input_file, original_stats, processed_stats,
        dc_estimate, args.remove_dc, args.output_dir
    )
    print("\nStage 2 completed successfully.")


if __name__ == "__main__":
    main()
