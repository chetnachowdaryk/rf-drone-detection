import argparse
import json
from pathlib import Path

import numpy as np


def load_inputs(detection_file, spectrum_file):
    detection_path = Path(detection_file).resolve()
    spectrum_path = Path(spectrum_file).resolve()

    if not detection_path.is_file():
        raise FileNotFoundError(detection_path)
    if not spectrum_path.is_file():
        raise FileNotFoundError(spectrum_path)

    with open(detection_path, "r", encoding="utf-8") as f:
        detections = json.load(f)

    recorded_spectrum = Path(detections["input_spectrum"]).resolve()
    if recorded_spectrum != spectrum_path:
        raise ValueError(
            "Detection result and spectrum do not belong to the same execution."
        )

    with np.load(spectrum_path, allow_pickle=False) as data:
        frequencies = data["frequencies_hz"].astype(float)
        magnitude_db = data["magnitude_db"].astype(float)

    if frequencies.ndim != 1 or magnitude_db.ndim != 1:
        raise ValueError("Spectrum arrays must be one-dimensional.")
    if len(frequencies) == 0 or len(frequencies) != len(magnitude_db):
        raise ValueError("Spectrum arrays are empty or have different lengths.")
    if not np.isfinite(frequencies).all() or not np.isfinite(magnitude_db).all():
        raise ValueError("Spectrum contains invalid values.")

    resolution = (
        float(np.median(np.abs(np.diff(frequencies))))
        if len(frequencies) > 1 else 0.0
    )
    return frequencies, magnitude_db, detections, detection_path, spectrum_path, resolution


def extract_features(frequencies, magnitude_db, detections, frequency_resolution):
    regions = detections.get("regions", [])
    background_db = float(detections["estimated_background_db"])
    features = []

    for number, region in enumerate(regions, start=1):
        start_bin = int(region["start_bin"])
        end_bin = int(region["end_bin"])

        if start_bin < 0 or end_bin < start_bin or end_bin >= len(frequencies):
            raise ValueError(f"Invalid bin indexes in detection region {number}.")

        region_freq = frequencies[start_bin:end_bin + 1]
        region_db = magnitude_db[start_bin:end_bin + 1]
        linear_magnitude = 10.0 ** (region_db / 20.0)
        spectral_power = linear_magnitude ** 2
        total_power = float(np.sum(spectral_power))

        if total_power > 0:
            centroid = float(np.sum(region_freq * spectral_power) / total_power)
            spread = float(np.sqrt(
                np.sum(((region_freq - centroid) ** 2) * spectral_power) / total_power
            ))
        else:
            centroid = None
            spread = None

        peak_index = int(np.argmax(region_db))
        peak_frequency = float(region_freq[peak_index])
        peak_magnitude = float(region_db[peak_index])

        features.append({
            "region_id": number,
            "start_frequency_hz": float(region_freq[0]),
            "end_frequency_hz": float(region_freq[-1]),
            "peak_frequency_hz": peak_frequency,
            "peak_magnitude_db": peak_magnitude,
            "bandwidth_estimate_hz": float(region_freq[-1] - region_freq[0]),
            "frequency_resolution_hz": frequency_resolution,
            "bandwidth_status": region.get("bandwidth_status", "not_recorded"),
            "bin_count": int(len(region_freq)),
            "integrated_spectral_power_proxy": total_power,
            "spectral_centroid_hz": centroid,
            "spectral_spread_hz": spread,
            "peak_to_background_db": float(peak_magnitude - background_db),
        })

    return features


def main():
    parser = argparse.ArgumentParser(description="Stage 5: Feature extraction")
    parser.add_argument("--detection", required=True, help="Exact detections.json")
    parser.add_argument("--spectrum", required=True, help="Exact spectrum.npz")
    parser.add_argument("--output-dir", required=True, help="Execution features folder")
    args = parser.parse_args()

    (
        frequencies, magnitude_db, detections,
        detection_path, spectrum_path, resolution
    ) = load_inputs(args.detection, args.spectrum)

    features = extract_features(
        frequencies, magnitude_db, detections, resolution
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "features.json"

    results = {
        "stage": 5,
        "method": "spectral_parameter_and_feature_extraction",
        "source_detection_file": str(detection_path),
        "source_spectrum_file": str(spectrum_path),
        "fft_frequency_resolution_hz": resolution,
        "candidate_region_count": len(features),
        "features": features,
        "notes": [
            "Features describe detected spectral regions, not confirmed drones.",
            "Integrated spectral power is a normalized proxy, not calibrated watts.",
            "Bandwidth is based on thresholded bin centres and may be resolution limited.",
        ],
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, allow_nan=False)

    print("\n--- Stage 5: Feature Extraction Results ---")
    print(f"Input detection: {detection_path}")
    print(f"Input spectrum: {spectrum_path}")
    print(f"Frequency resolution: {resolution:.2f} Hz")
    print(f"Candidate regions processed: {len(features)}")
    for item in features:
        print(
            f"Region {item['region_id']}: "
            f"peak={item['peak_frequency_hz']/1000:.2f} kHz, "
            f"bandwidth={item['bandwidth_estimate_hz']:.2f} Hz, "
            f"centroid={item['spectral_centroid_hz']}"
        )
    print(f"Feature results saved: {output_path}")


if __name__ == "__main__":
    main()
