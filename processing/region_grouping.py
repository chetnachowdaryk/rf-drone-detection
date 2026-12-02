import argparse
import json
from pathlib import Path
from statistics import median


def load_features(input_file):
    with open(input_file, "r") as f:
        data = json.load(f)

    features = data.get("features")

    if not isinstance(features, list):
        raise ValueError("Invalid feature JSON: 'features' list not found.")

    return data, features


def group_regions(features, resolution, gap_bins, max_span_hz, sample_rate):

    gap_limit_hz = gap_bins * resolution
    nyquist = sample_rate / 2

    features = sorted(
        features,
        key=lambda x: x["start_frequency_hz"]
    )

    groups = []

    # Original sequential frequency grouping.
    for record in features:

        if not groups:
            groups.append([record])
            continue

        current = groups[-1]

        gap = (
            record["start_frequency_hz"]
            - current[-1]["end_frequency_hz"]
        )

        proposed_span = (
            record["end_frequency_hz"]
            - current[0]["start_frequency_hz"]
        )

        if gap <= gap_limit_hz and proposed_span <= max_span_hz:
            current.append(record)
        else:
            groups.append([record])

    # Circular grouping across the Nyquist boundary.
    wraps_nyquist = False
    circular_gap_hz = None
    circular_span_hz = None

    if len(groups) >= 2:

        first_group = groups[0]
        last_group = groups[-1]

        circular_gap_hz = (
            nyquist - last_group[-1]["end_frequency_hz"]
            + first_group[0]["start_frequency_hz"] + nyquist
        )

        circular_span_hz = (
            nyquist - last_group[0]["start_frequency_hz"]
            + first_group[-1]["end_frequency_hz"] + nyquist
        )

        if (
            0 <= circular_gap_hz <= gap_limit_hz
            and circular_span_hz <= max_span_hz
        ):

            # Positive-frequency group followed by negative-frequency group.
            merged_group = last_group + first_group

            groups = [merged_group] + groups[1:-1]

            wraps_nyquist = True

    results = []

    for group_id, members in enumerate(groups, start=1):

        is_wrap_group = (
            wraps_nyquist
            and group_id == 1
        )

        if is_wrap_group:

            # Circular representation:
            # Start is on the positive side.
            # End is on the negative side.
            start = min(
                x["start_frequency_hz"] for x in members
                if x["start_frequency_hz"] >= 0
            )

            end = max(
                x["end_frequency_hz"] for x in members
                if x["end_frequency_hz"] < 0
            )

            group_span = (
                nyquist - start + end + nyquist
            )

        else:

            start = min(
                x["start_frequency_hz"] for x in members
            )

            end = max(
                x["end_frequency_hz"] for x in members
            )

            group_span = end - start

        strongest = max(
            members,
            key=lambda x: x["peak_magnitude_db"]
        )

        magnitudes = [
            x["peak_magnitude_db"] for x in members
        ]

        power_proxy = sum(
            x["integrated_spectral_power_proxy"]
            for x in members
        )

        results.append({

            "group_id": group_id,

            "member_count": len(members),

            "member_region_ids": [
                x["region_id"] for x in members
            ],

            "start_frequency_hz": start,

            "end_frequency_hz": end,

            "group_span_hz": group_span,

            "circular_gap_hz": (
                circular_gap_hz if is_wrap_group else None
            ),

            "wraps_nyquist": is_wrap_group,

            "strongest_peak_frequency_hz":
                strongest["peak_frequency_hz"],

            "strongest_peak_magnitude_db":
                strongest["peak_magnitude_db"],

            "median_member_peak_magnitude_db":
                median(magnitudes),

            "integrated_spectral_power_proxy_sum":
                power_proxy,

            "total_member_bin_count": sum(
                x["bin_count"] for x in members
            ),

            "crosses_dc": start < 0 < end if not is_wrap_group else False,

            "near_negative_nyquist_edge": (
                is_wrap_group or abs(start + nyquist) <= max_span_hz
            ),

            "near_positive_nyquist_edge": (
                is_wrap_group or abs(end - nyquist) <= max_span_hz
            ),

            "contains_wideband_member": any(
                x["bandwidth_estimate_hz"] > max_span_hz
                for x in members
            )
        })

    return results, circular_gap_hz, circular_span_hz


def validate_groups(features, groups):

    original_ids = [x["region_id"] for x in features]

    grouped_ids = [
        region_id
        for group in groups
        for region_id in group["member_region_ids"]
    ]

    checks = {

        "original_region_count": len(original_ids),

        "grouped_region_count": len(grouped_ids),

        "all_regions_accounted_for":
            len(original_ids) == len(grouped_ids),

        "no_missing_region_ids":
            set(original_ids) == set(grouped_ids),

        "no_duplicate_region_ids":
            len(grouped_ids) == len(set(grouped_ids)),

        "all_groups_nonempty":
            all(group["member_count"] > 0 for group in groups)
    }

    checks["validation_passed"] = all([
        checks["all_regions_accounted_for"],
        checks["no_missing_region_ids"],
        checks["no_duplicate_region_ids"],
        checks["all_groups_nonempty"]
    ])

    return checks


def main():

    parser = argparse.ArgumentParser(
        description="Group nearby RF spectral candidate regions with circular Nyquist handling."
    )

    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--sample-rate", type=float, required=True)
    parser.add_argument("--gap-bins", type=int, default=5)
    parser.add_argument("--max-span-hz", type=float, default=5000)

    args = parser.parse_args()

    if args.sample_rate <= 0:
        parser.error("Sample rate must be positive.")

    if args.gap_bins < 0 or args.max_span_hz <= 0:
        parser.error("Grouping thresholds must be valid positive values.")

    input_file = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data, features = load_features(input_file)

    resolution = float(data["fft_frequency_resolution_hz"])

    groups, circular_gap, circular_span = group_regions(
        features,
        resolution,
        args.gap_bins,
        args.max_span_hz,
        args.sample_rate
    )

    validation = validate_groups(features, groups)

    wrap_groups = [
        g for g in groups if g["wraps_nyquist"]
    ]

    output = {

        "stage": "Stage 5.5 - Candidate Region Grouping",

        "method":
            "Sequential frequency-gap grouping with circular Nyquist boundary handling",

        "status": "production",

        "source_feature_file": str(input_file),

        "configuration": {

            "gap_bins": args.gap_bins,

            "gap_limit_hz": args.gap_bins * resolution,

            "max_group_span_hz": args.max_span_hz,

            "frequency_resolution_hz": resolution,

            "sample_rate_hz": args.sample_rate
        },

        "original_candidate_region_count": len(features),

        "group_count": len(groups),

        "circular_nyquist_group_count": len(wrap_groups),

        "circular_boundary_gap_hz": circular_gap,

        "circular_group_span_hz": circular_span,

        "groups": groups,

        "validation": validation,

        "note": (
            "Groups represent nearby spectral candidate regions. "
            "Nyquist-wrapping groups use circular frequency representation. "
            "They are not confirmed physical transmissions or drone signals."
        )
    }

    with open(output_dir / "groups.json", "w") as f:
        json.dump(output, f, indent=4)

    multi_groups = [
        g for g in groups if g["member_count"] > 1
    ]

    summary = {

        "original_regions": len(features),

        "total_groups": len(groups),

        "multi_member_groups": len(multi_groups),

        "regions_combined": len(features) - len(groups),

        "largest_group_size": max(
            (g["member_count"] for g in groups),
            default=0
        ),

        "dc_crossing_groups": sum(
            g["crosses_dc"] for g in groups
        ),

        "negative_nyquist_edge_groups": sum(
            g["near_negative_nyquist_edge"] for g in groups
        ),

        "positive_nyquist_edge_groups": sum(
            g["near_positive_nyquist_edge"] for g in groups
        ),

        "circular_nyquist_groups": len(wrap_groups),

        "validation": validation
    }

    with open(output_dir / "grouping_summary.json", "w") as f:
        json.dump(summary, f, indent=4)

    print("\nCIRCULAR CANDIDATE REGION GROUPING")
    print("=" * 55)

    print("Original regions:", len(features))
    print("Total groups:", len(groups))
    print("Multi-member groups:", len(multi_groups))
    print("Regions combined:", len(features) - len(groups))
    print("Circular Nyquist groups:", len(wrap_groups))
    print("Circular boundary gap:", circular_gap)
    print("Circular group span:", circular_span)
    print("Largest group:", summary["largest_group_size"])
    print("DC-crossing groups:", summary["dc_crossing_groups"])

    print(
        "Negative Nyquist-edge groups:",
        summary["negative_nyquist_edge_groups"]
    )

    print(
        "Positive Nyquist-edge groups:",
        summary["positive_nyquist_edge_groups"]
    )

    print(
        "Validation:",
        "PASSED" if validation["validation_passed"] else "FAILED"
    )

    print("\nOutput directory:", output_dir)


if __name__ == "__main__":
    main()
