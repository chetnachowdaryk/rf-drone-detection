import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# ============================================================
# STAGE 4 VERSION 2: CONFIGURATION
# ============================================================

K = 6.0
BLOCK_SIZE = 4096

LOWER_TAIL_PERCENT = 70
MIN_BINS = 1
MAX_GAP_BINS = 2

MAX_PLOT_POINTS = 100_000


# ============================================================
# 1. LOAD SPECTRUM
# ============================================================

def load_spectrum(spectrum_path):

    path = Path(spectrum_path).resolve()

    if not path.is_file():
        raise FileNotFoundError(f"Spectrum not found: {path}")

    with np.load(path, allow_pickle=False) as data:

        frequencies = data["frequencies_hz"]
        magnitude_db = data["magnitude_db"]

    if frequencies.ndim != 1 or magnitude_db.ndim != 1:
        raise ValueError("Spectrum arrays must be one-dimensional.")

    if len(frequencies) == 0 or len(frequencies) != len(magnitude_db):
        raise ValueError("Spectrum arrays are empty or incompatible.")

    if not np.isfinite(frequencies).all():
        raise ValueError("Invalid frequency values.")

    if not np.isfinite(magnitude_db).all():
        raise ValueError("Invalid magnitude values.")

    if len(frequencies) > 1 and not np.all(np.diff(frequencies) > 0):
        raise ValueError("Frequencies must be strictly increasing.")

    return frequencies, magnitude_db, path


# ============================================================
# 2. LOWER-TAIL NOISE ESTIMATION
# ============================================================

def estimate_noise(values):

    values = np.asarray(values, dtype=np.float64)

    if len(values) == 0:
        raise ValueError("Cannot estimate noise from empty data.")

    cutoff = np.percentile(values, LOWER_TAIL_PERCENT)

    background = values[values <= cutoff]

    noise_floor = float(np.median(background))

    mad = float(np.median(np.abs(background - noise_floor)))

    robust_spread = 1.4826 * mad

    if robust_spread < 1e-6:
        robust_spread = float(np.std(background))

    if robust_spread < 1e-6:
        robust_spread = 0.5

    return noise_floor, robust_spread


# ============================================================
# 3. LOCAL ADAPTIVE THRESHOLD
# ============================================================

def calculate_local_thresholds(magnitude_db):

    total_bins = len(magnitude_db)

    global_noise, global_spread = estimate_noise(magnitude_db)

    global_threshold = global_noise + K * global_spread

    block_centers = []
    block_thresholds = []

    for start in range(0, total_bins, BLOCK_SIZE):

        end = min(start + BLOCK_SIZE, total_bins)

        block = magnitude_db[start:end]

        local_noise, local_spread = estimate_noise(block)

        local_threshold = local_noise + K * local_spread

        block_centers.append((start + end - 1) / 2)

        block_thresholds.append(local_threshold)

    local_thresholds = np.interp(
        np.arange(total_bins),
        block_centers,
        block_thresholds
    )

    return (
        global_noise,
        global_spread,
        global_threshold,
        local_thresholds
    )


# ============================================================
# 4. REGION GROUPING
# ============================================================

def group_detected_bins(detected):

    padded = np.concatenate(([False], detected, [False]))

    changes = np.diff(padded.astype(np.int8))

    starts = np.where(changes == 1)[0]

    ends = np.where(changes == -1)[0]

    if len(starts) == 0:
        return []

    regions = []

    current_start = int(starts[0])

    current_end = int(ends[0])

    for start, end in zip(starts[1:], ends[1:]):

        gap = int(start) - current_end

        if gap <= MAX_GAP_BINS:

            current_end = int(end)

        else:

            regions.append((current_start, current_end))

            current_start = int(start)

            current_end = int(end)

    regions.append((current_start, current_end))

    return regions


# ============================================================
# 5. SIGNAL DETECTION AND CHARACTERIZATION
# ============================================================

def detect_signals(frequencies, magnitude_db):

    if len(frequencies) != len(magnitude_db):
        raise ValueError("Array lengths must match.")

    if len(frequencies) == 0:
        raise ValueError("Spectrum cannot be empty.")

    if not np.isfinite(frequencies).all():
        raise ValueError("Invalid frequencies.")

    if not np.isfinite(magnitude_db).all():
        raise ValueError("Invalid magnitude values.")

    if len(frequencies) > 1 and not np.all(np.diff(frequencies) > 0):
        raise ValueError("Frequencies must be increasing.")

    (
        noise_floor,
        robust_spread,
        threshold,
        local_thresholds
    ) = calculate_local_thresholds(magnitude_db)

    frequency_resolution = (
        float(np.median(np.diff(frequencies)))
        if len(frequencies) > 1 else 0.0
    )

    detected = magnitude_db > local_thresholds

    grouped_regions = group_detected_bins(detected)

    regions = []

    for start, end in grouped_regions:

        bin_count = end - start

        if bin_count < MIN_BINS:
            continue

        peak_index = start + int(
            np.argmax(magnitude_db[start:end])
        )

        peak_magnitude = float(magnitude_db[peak_index])

        local_threshold = float(local_thresholds[peak_index])

        excess_db = peak_magnitude - local_threshold

        confidence = float(
            1.0 - np.exp(-max(excess_db, 0.0) / 10.0)
        )

        start_frequency = float(frequencies[start])

        end_frequency = float(frequencies[end - 1])

        is_dc_candidate = (
            start_frequency <= 0 <= end_frequency
        )

        bandwidth = end_frequency - start_frequency

        regions.append({

            "start_frequency_hz": start_frequency,

            "end_frequency_hz": end_frequency,

            "peak_frequency_hz": float(frequencies[peak_index]),

            "is_dc_candidate": bool(is_dc_candidate),

            "peak_magnitude_db": peak_magnitude,

            "local_threshold_db": local_threshold,

            "bandwidth_estimate_hz": float(bandwidth),

            "frequency_resolution_hz": frequency_resolution,

            "bandwidth_status": (
                "single_bin_resolution_limited"
                if bin_count == 1
                else "thresholded_bin_center_span"
            ),

            "start_bin": int(start),

            "end_bin": int(end - 1),

            "bin_count": int(bin_count),

            "excess_above_threshold_db": float(excess_db),

            "detection_confidence_score": confidence,

        })

    return (
        noise_floor,
        robust_spread,
        threshold,
        regions,
        frequency_resolution,
        local_thresholds
    )


# ============================================================
# 6. PLOT DETECTION RESULTS
# ============================================================

def plot_detections(
    frequencies,
    magnitude_db,
    local_thresholds,
    regions,
    output_dir
):

    output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    step = max(
        1,
        int(np.ceil(len(frequencies) / MAX_PLOT_POINTS))
    )

    plot_path = output_dir / "detection_plot.png"

    fig, ax = plt.subplots(figsize=(13, 6))

    ax.plot(
        frequencies[::step] / 1000,
        magnitude_db[::step],
        linewidth=0.7,
        label="Spectrum"
    )

    ax.plot(
        frequencies[::step] / 1000,
        local_thresholds[::step],
        linestyle="--",
        linewidth=1,
        label="Adaptive threshold"
    )

    for index, region in enumerate(regions):

        ax.scatter(
            region["peak_frequency_hz"] / 1000,
            region["peak_magnitude_db"],
            marker="x",
            label="Candidate peak" if index == 0 else None
        )

    ax.set_title("Stage 4 Version 2: Adaptive RF Detection")

    ax.set_xlabel("Frequency offset (kHz)")

    ax.set_ylabel("Magnitude (dB)")

    ax.grid(True)

    ax.legend()

    fig.tight_layout()

    fig.savefig(plot_path, dpi=120)

    plt.close(fig)

    return plot_path


# ============================================================
# 7. MAIN EXECUTION
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Stage 4 Version 2: Adaptive RF detection"
    )

    parser.add_argument(
        "--input",
        required=True
    )

    parser.add_argument(
        "--output-dir",
        required=True
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    frequencies, magnitude_db, input_path = load_spectrum(
        args.input
    )

    (
        noise_floor,
        spread,
        threshold,
        regions,
        resolution,
        local_thresholds
    ) = detect_signals(frequencies, magnitude_db)

    plot_path = plot_detections(
        frequencies,
        magnitude_db,
        local_thresholds,
        regions,
        output_dir
    )

    results = {

        "stage": 4,

        "detector_version": "2.0",

        "input_spectrum": str(input_path),

        "method": "lower_tail_blockwise_adaptive_threshold_with_gap_merging",

        "threshold_multiplier": K,

        "block_size_bins": BLOCK_SIZE,

        "lower_tail_percent": LOWER_TAIL_PERCENT,

        "maximum_gap_bins": MAX_GAP_BINS,

        "estimated_background_db": noise_floor,

        "estimated_robust_spread_db": spread,

        "threshold_db": threshold,

        "fft_frequency_resolution_hz": resolution,

        "candidate_region_count": len(regions),

        "regions": regions,

        "plot_file": str(plot_path.resolve()),

        "note": (
            "Candidate RF regions only; "
            "not confirmed drone detections. "
            "Confidence is a heuristic ranking score, "
            "not a calibrated probability."
        )

    }

    output_path = output_dir / "detections.json"

    with open(output_path, "w", encoding="utf-8") as file:

        json.dump(
            results,
            file,
            indent=4,
            allow_nan=False
        )

    print("\nSTAGE 4 VERSION 2 RESULTS")

    print("=" * 45)

    print(f"Input: {input_path}")

    print(f"Background: {noise_floor:.2f} dB")

    print(f"Robust spread: {spread:.2f} dB")

    print(f"Global threshold: {threshold:.2f} dB")

    print(f"Frequency resolution: {resolution:.2f} Hz")

    print(f"Candidate regions: {len(regions)}")

    print(f"Detection JSON: {output_path}")

    print(f"Detection plot: {plot_path}")


if __name__ == "__main__":

    main()