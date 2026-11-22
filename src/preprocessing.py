"""Digits 3-D preprocessing

Authors
-------
Ondřej Beneš <Ondrej.Benes@student.lut.fi>
"""

import re
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np

DATA_ZIP = Path("../digits_3d_training_data.zip")
N_POINTS = 32
INVALID_ENTRIES = [
    "stroke_1_0032",
    "stroke_2_0079",
    "stroke_4_0044",
    "stroke_8_0021",
    "stroke_8_0036",
]


# Load the CSV trajectories and labels
def load_dataset(zip_path):
    raw_trajectories, y, names = [], [], []

    with ZipFile(zip_path) as archive:
        csv_names = sorted(
            name for name in archive.namelist() if name.lower().endswith(".csv")
        )

        for name in csv_names:
            if Path(name).stem in INVALID_ENTRIES:
                continue

            points = np.loadtxt(BytesIO(archive.read(name)), delimiter=",")

            match = re.search(r"stroke_(\d+)_", Path(name).name)
            if match is None:
                continue

            raw_trajectories.append(points)  # stroke
            y.append(int(match.group(1)))  # class (digit)
            names.append(name)  # filename

    # Raw data exploration
    explore_dataset(raw_trajectories)

    # Preprocess all trajectories
    X = np.asarray(
        [preprocess_stroke(points) for points in raw_trajectories], dtype=np.float32
    )

    return X, np.asarray(y), names


# Data exploration
def explore_dataset(trajectories):
    lengths = np.array([len(p) for p in trajectories])

    all_points = np.vstack(trajectories)

    valid = np.isfinite(all_points).all(axis=1)
    zero_points = np.all(all_points == 0, axis=1)

    print(f"Number of strokes: {len(trajectories)}")
    print(f"Total recorded points: {len(all_points)}")

    print("\nTrajectory lengths:")
    print(f"  Minimum: {lengths.min()}")
    print(f"  Maximum: {lengths.max()}")
    print(f"  Mean:    {lengths.mean():.2f}")
    print(f"  Median:  {np.median(lengths):.2f}")
    print(f"  Std:     {lengths.std():.2f}")

    print("\nData quality:")
    print(f"  Non-finite points: {np.sum(~valid)}")
    print(f"  Zero-valued points: {np.sum(zero_points)}")

    print("\nConsecutive movements:")
    distances = np.concatenate(
        [np.linalg.norm(np.diff(p, axis=0), axis=1) for p in trajectories if len(p) > 1]
    )

    print(f"  Mean distance:   {distances.mean():.4f}")
    print(f"  Median distance: {np.median(distances):.4f}")
    print(f"  Maximum distance: {distances.max():.4f}")


# Clean, smooth, project to the PCA plane, resample, and normalize one stroke
def preprocess_stroke(points):
    points = np.asarray(points, dtype=float)

    # Remove non-finite points
    finite = np.isfinite(points).all(axis=1)
    if np.sum(finite) >= 3:
        points = points[finite]
    else:
        points = np.zeros((1, 3))

    # Remove invalid points (0,0,0)
    nonzero = ~np.all(points == 0, axis=1)
    if np.sum(nonzero) >= 3:
        points = points[nonzero]

    # Remove duplicates
    if len(points) > 1:
        keep = np.r_[True, np.any(np.diff(points, axis=0) != 0, axis=1)]
        if np.sum(keep) >= 3:
            points = points[keep]

    # Smoothing
    if len(points) >= 3:
        padded = np.pad(
            points, ((1, 1), (0, 0)), mode="edge"
        )  # pad the boundary for smoothing
        points = (padded[:-2] + padded[1:-1] + padded[2:]) / 3.0  # averaging 3 points

    # Fit the least-squares plane with PCA
    centered = points - points.mean(axis=0)  # center
    covariance = centered.T @ centered / max(len(centered) - 1, 1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)

    # Plane normal from PCA
    normal = eigenvectors[:, 0]

    # Orient the normal for positive Z
    if normal[2] < 0:
        normal = -normal

    # Use X axis as the orientation reference
    reference_axis = np.array([1.0, 0.0, 0.0])
    axis_1 = reference_axis - np.dot(reference_axis, normal) * normal

    # If X is perpendicular, use Z
    if np.linalg.norm(axis_1) < 0.5:
        reference_axis = np.array([0.0, 0.0, 1.0])
        axis_1 = reference_axis - np.dot(reference_axis, normal) * normal

    axis_1 /= np.linalg.norm(axis_1)

    # Construct second axis
    axis_2 = np.cross(normal, axis_1)
    axis_2 /= np.linalg.norm(axis_2)

    # Project points into 2D
    points_2d = centered @ np.column_stack((axis_1, axis_2))

    # Resample, keeping order
    if len(points_2d) >= 3:
        segment_lengths = np.linalg.norm(np.diff(points_2d, axis=0), axis=1)
        cumulative_length = np.r_[0.0, np.cumsum(segment_lengths)]

        # Set equal spacing between points
        target_length = np.linspace(0.0, cumulative_length[-1], N_POINTS)
        resampled = np.column_stack(
            [
                np.interp(target_length, cumulative_length, points_2d[:, dim])
                for dim in range(2)
            ]
        )
    else:
        resampled = np.repeat(points_2d[:1], N_POINTS, axis=0)

    # Centre and scale preserving the ratio
    resampled -= resampled.mean(axis=0)
    scale = np.max(np.ptp(resampled, axis=0))
    resampled /= scale
    return resampled.reshape(2 * N_POINTS)


# Process and save all preprocessed digit figures
if __name__ == "__main__":
    X, labels, filenames = load_dataset(DATA_ZIP)

    # Create output directory
    output_dir = Path("../preprocessed_digits")
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loaded samples: {len(X)}")
    print(f"Dataset shape: X={X.shape}, y={labels.shape}")
    print(f"Saving figures to: {output_dir}/")

    # Generate and save each digit
    for i, vector in enumerate(X):
        points = vector.reshape(N_POINTS, 2)

        output_name = Path(filenames[i]).name.replace(".csv", ".png")
        output_path = output_dir / output_name

        plt.figure(figsize=(5, 5))
        plt.plot(points[:, 0], points[:, 1], "o-", markersize=3)
        plt.scatter(*points[0], color="green", label="start", zorder=3)
        plt.scatter(*points[-1], color="red", label="end", zorder=3)

        plt.title(f"Digit {labels[i]} (32 ordered points)")
        plt.axis("equal")
        plt.grid(True)
        plt.legend()

        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
