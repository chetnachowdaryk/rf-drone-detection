import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


DEFAULT_FFT_SIZE = 1048576
DEFAULT_OVERLAP = 0.5
VALIDATION_CHUNK_SIZE = 1048576


def load_iq(input_path):
    """Load and validate I/Q data using memory mapping."""

    path = Path(input_path).resolve()

    if not path.is_file():
        raise FileNotFoundError(path)

    iq = np.load(path, mmap_mode="r", allow_pickle=False)

    if iq.ndim != 1 or iq.size == 0:
        raise ValueError("I/Q data must be a non-empty 1D array.")

    if not np.iscomplexobj(iq):
        raise ValueError("Input must contain complex I/Q samples.")

    for start in range(0, len(iq), VALIDATION_CHUNK_SIZE):
        chunk = iq[start:start + VALIDATION_CHUNK_SIZE]

        if not np.isfinite(chunk).all():
            raise ValueError(
                f"Invalid I/Q samples near index {start}."
            )

    return iq, path


def extract_spectrum(iq, sample_rate, fft_size, overlap):
    """Calculate an averaged spectrum using overlapping FFT segments."""

    sample_count = len(iq)

    # Adapt FFT size for smaller datasets.
    if sample_count < fft_size:
        fft_size = 2 ** int(np.floor(np.log2(sample_count)))

    if fft_size < 2:
        raise ValueError("At least two samples are required.")

    step_size = max(1, int(fft_size * (1 - overlap)))

    # Generate segment positions.
    starts = list(range(0, sample_count - fft_size + 1, step_size))

    # Include the final samples by adding a final full-length segment.
    final_start = sample_count - fft_size

    if not starts or starts[-1] != final_start:
        starts.append(final_start)

    window = np.hanning(fft_size)
    window_sum = np.sum(window)

    accumulated_power = np.zeros(fft_size, dtype=np.float64)

    for index, start in enumerate(starts, start=1):

        segment = np.asarray(
            iq[start:start + fft_size],
            dtype=np.complex64
        )

        windowed_segment = segment * window

        fft_values = np.fft.fft(windowed_segment)

        amplitude = np.abs(fft_values) / window_sum

        accumulated_power += amplitude ** 2

        if index % 25 == 0 or index == len(starts):
            print(f"Processed segments: {index}/{len(starts)}")

    average_power = accumulated_power / len(starts)

    average_power = np.fft.fftshift(average_power)

    frequencies = np.fft.fftshift(
        np.fft.fftfreq(fft_size, d=1.0 / sample_rate)
    )

    # Power dB is numerically equivalent to RMS amplitude dB.
    magnitude_db = 10 * np.log10(average_power + 1e-24)

    peak_index = int(np.argmax(average_power))

    peak_frequency = float(frequencies[peak_index])

    resolution = float(sample_rate / fft_size)

    return (
        frequencies,
        magnitude_db,
        peak_frequency,
        resolution,
        len(starts),
        fft_size
    )


def main():

    parser = argparse.ArgumentParser(
        description="Stage 3: Adaptive spectrum extraction"
    )

    parser.add_argument("--input", required=True)
    parser.add_argument("--sample-rate", type=float, required=True)
    parser.add_argument("--output-dir", required=True)

    parser.add_argument(
        "--fft-size",
        type=int,
        default=DEFAULT_FFT_SIZE
    )

    parser.add_argument(
        "--overlap",
        type=float,
        default=DEFAULT_OVERLAP
    )

    args = parser.parse_args()

    if not np.isfinite(args.sample_rate) or args.sample_rate <= 0:
        parser.error("Sample rate must be positive and finite.")

    if args.fft_size < 2:
        parser.error("FFT size must be at least 2.")

    if not np.isfinite(args.overlap) or not 0 <= args.overlap < 1:
        parser.error("Overlap must be between 0 and less than 1.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    iq, input_path = load_iq(args.input)

    print("\nStarting adaptive spectrum extraction...")
    print(f"Input samples: {len(iq)}")
    print(f"Requested FFT size: {args.fft_size}")
    print(f"Overlap: {args.overlap * 100:.0f}%")

    (
        frequencies,
        magnitude_db,
        peak_frequency,
        resolution,
        segment_count,
        actual_fft_size
    ) = extract_spectrum(
        iq,
        args.sample_rate,
        args.fft_size,
        args.overlap
    )

    # Save spectrum in the format expected by later stages.
    spectrum_path = output_dir / "spectrum.npz"

    np.savez_compressed(
        spectrum_path,
        frequencies_hz=frequencies,
        magnitude_db=magnitude_db
    )

    metadata = {
        "stage": 3,
        "input_file": str(input_path),
        "sample_count": int(len(iq)),
        "sample_rate_hz": float(args.sample_rate),
        "spectrum_method": "Welch-style averaged power spectrum",
        "fft_size": int(actual_fft_size),
        "segment_overlap": float(args.overlap),
        "segment_count": int(segment_count),
        "frequency_resolution_hz": resolution,
        "peak_frequency_hz": peak_frequency,
        "spectrum_file": str(spectrum_path.resolve()),
        "magnitude_units": "normalized dB",
        "window": "Hann"
    }

    metadata_path = output_dir / "spectrum_metadata.json"

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4, allow_nan=False)

    # Generate spectrum plot.
    max_plot_points = 100000

    plot_step = max(
        1,
        int(np.ceil(len(frequencies) / max_plot_points))
    )

    plot_path = output_dir / "spectrum.png"

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(
        frequencies[::plot_step] / 1000,
        magnitude_db[::plot_step],
        linewidth=0.7,
        label="Averaged Spectrum"
    )

    ax.axvline(
        peak_frequency / 1000,
        linestyle="--",
        label=f"Peak: {peak_frequency / 1000:.2f} kHz"
    )

    ax.set_xlabel("Frequency offset (kHz)")
    ax.set_ylabel("Normalized Magnitude (dB)")
    ax.set_title("RF Signal Spectrum")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(plot_path, dpi=120)
    plt.close(fig)

    print("\n--- Stage 3 Results ---")
    print(f"Samples: {len(iq)}")
    print(f"FFT size: {actual_fft_size}")
    print(f"Segments processed: {segment_count}")
    print(f"Frequency resolution: {resolution:.4f} Hz")
    print(f"Strongest frequency: {peak_frequency / 1000:.2f} kHz")
    print(f"Frequency bins: {len(frequencies)}")
    print(f"Spectrum: {spectrum_path}")
    print(f"Metadata: {metadata_path}")
    print(f"Plot: {plot_path}")


if __name__ == "__main__":
    main()