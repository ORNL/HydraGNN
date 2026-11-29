"""Convert the trusted original Micro2D full export to compact physical targets."""

import argparse
import pickle
from pathlib import Path

import numpy as np


def load_pickle(path: Path):
    with path.open("rb") as handle:
        return pickle.load(handle)


def convert(source: Path, residual_source: Path, output: Path) -> None:
    records = load_pickle(source)
    residual_records = load_pickle(residual_source)
    expected = (9974, 6, 4)
    fields = {}
    for field in ("C_fem", "C_mfa", "C_diff", "C_coefs_diff"):
        values = np.stack([record[field] for record in records])
        if values.shape != expected or not np.isfinite(values).all():
            raise ValueError(f"Invalid original {field} array {values.shape}")
        fields[field] = values
    prepared = np.stack([record["C_coefs_diff"] for record in residual_records])
    if not np.array_equal(fields["C_coefs_diff"], prepared):
        raise ValueError("Full and lightweight Micro2D residual arrays differ")
    for index, (original, prepared_record) in enumerate(
        zip(records, residual_records, strict=True)
    ):
        if not np.array_equal(original["centroids"], prepared_record["centroids"]):
            raise ValueError(f"Micro2D centroid order differs at index {index}")
    if not np.array_equal(fields["C_mfa"], fields["C_diff"]):
        raise ValueError(
            "The mechanical baseline differs from the verified DEM baseline"
        )
    implied = flatten(
        np.eye(3) - np.linalg.solve(matrix(fields["C_diff"]), matrix(fields["C_fem"]))
    )
    if not np.allclose(implied, fields["C_coefs_diff"], rtol=1e-5, atol=1e-7):
        raise ValueError("Physical matrices do not match the residual targets")
    # Use exclusive creation so the original and any existing export stay intact.
    with output.open("xb") as handle:
        np.savez_compressed(
            handle,
            c_fem=fields["C_fem"],
            c_mfa=fields["C_mfa"],
            c_diff=fields["C_diff"],
            log10_contrasts=np.array([1, 2, 3, -1, -2, -3]),
        )
    print(
        "C_mfa exact equality to C_diff:",
        np.array_equal(fields["C_mfa"], fields["C_diff"]),
    )
    print(
        "Max absolute difference C_mfa vs C_diff:",
        np.abs(fields["C_mfa"] - fields["C_diff"]).max(),
    )
    for field in ("C_mfa", "C_diff"):
        baseline = matrix(fields[field])
        target = matrix(fields["C_fem"])
        residual = np.eye(3) - np.linalg.solve(baseline, target)
        expected_residual = fields["C_coefs_diff"]
        error = np.abs(flatten(residual) - expected_residual)
        print(
            field, "max forward residual difference", error.max(), "mean", error.mean()
        )
        predicted_physical = flatten(baseline @ (np.eye(3) - matrix(expected_residual)))
        error_physical = np.abs(predicted_physical - fields["C_fem"])
        print(
            field,
            "archive inverse max physical difference",
            error_physical.max(),
            "mean",
            error_physical.mean(),
        )


def matrix(v):
    m = np.zeros(v.shape[:-1] + (3, 3), dtype=v.dtype)
    m[..., 0, 0] = v[..., 0]
    m[..., 0, 1] = v[..., 1]
    m[..., 1, 0] = v[..., 1]
    m[..., 1, 1] = v[..., 2]
    m[..., 2, 2] = v[..., 3]
    return m


def flatten(m):
    return m[..., (0, 0, 1, 2), (0, 1, 1, 2)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Trusted original VoidSmall_data_iso.pkl",
    )
    parser.add_argument(
        "--residual-source",
        type=Path,
        required=True,
        help="Matching trusted VoidSmall_data_C_coefs_diff.pkl",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    convert(args.source, args.residual_source, args.output)
