"""Digits 3-D preprocessing.

Authors
-------
Ondřej Beneš <Ondrej.Benes@student.lut.fi>

Purpose
-------
Loads digit-stroke CSV files from the training archive, explores the raw
trajectories, converts each stroke into 32 ordered 2D points (64 features),
and saves plots of the preprocessed strokes.

Usage
-----
Expected directory layout:
    project_directory/
        digits_3d_training_data.zip
        preprocessed_digits/
        source_directory/
            preprocess_digits.py

Run from any working directory with:
    python path/to/source_directory/preprocess_digits.py

Input and output paths are resolved relative to this script's location.
"""

import re
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np

# Resolve paths relative to this script, assuming the archive and output
# directory are in the project directory one level above the script.
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
DATA_ZIP = PROJECT_DIR / "digits_3d_training_data.zip"
N_POINTS = 32
INVALID_ENTRIES = [
    "stroke_1_0032",
    "stroke_2_0079",
    "stroke_4_0044",
    "stroke_8_0021",
    "stroke_8_0036",
]


# Load the CSV trajectories and labels
def load_dataset(zip_path, explore=False):
    """Load trajectories and digit labels from a ZIP archive.

    Reads CSV files in sorted order, skips filenames listed in
    ``INVALID_ENTRIES``, extracts the digit label from each filename,
    and preprocesses each stroke. Raw data exploration is performed
    only when the ``explore`` parameter is set to True.

    Usage
    -----
    ``X, labels, filenames = load_dataset(DATA_ZIP)``
    ``X, labels, filenames = load_dataset(DATA_ZIP, explore=True)``

    Parameters
    ----------
    zip_path : pathlib.Path or str
        Path to the ZIP archive containing the stroke CSV files.
    explore : bool, optional
        If True, prints descriptive statistics about the raw trajectories
        before preprocessing. Defaults to False.

    Returns
    -------
    X : numpy.ndarray
        Preprocessed data. Each row contains 64 values representing
        32 ordered 2D points.
    labels : numpy.ndarray
        Integer digit label corresponding to each row in ``X``.
    names : list of str
        Archive filenames corresponding to the rows in ``X``.
    """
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
    if explore:
        explore_dataset(raw_trajectories)

    # Preprocess all trajectories
    X = np.asarray(
        [preprocess_stroke(points) for points in raw_trajectories], dtype=np.float32
    )

    return X, np.asarray(y), names


# Data exploration
def explore_dataset(trajectories):
    """Print summary statistics describing the raw trajectories.

    Reports the number of strokes and recorded points, trajectory-length
    statistics, counts of non-finite and all-zero points, and distances
    between consecutive points.

    Usage
    -----
    ``explore_dataset(raw_trajectories)``

    Parameters
    ----------
    trajectories : sequence of numpy.ndarray
        Raw strokes. Each stroke is expected to be an M-by-3 array, with
        one (x, y, z) coordinate triplet per row.

    Returns
    -------
    None
        Prints the exploration results to the console.
    """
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
    """Convert one 3D stroke into a normalized 64-value feature vector.

    The function removes selected invalid and duplicate points, smooths the
    trajectory, estimates a best-fit plane with PCA, projects the points
    into 2D, resamples the trajectory to ``N_POINTS`` points, and centres
    and scales the result while preserving its aspect ratio.

    Usage
    -----
    ``feature_vector = preprocess_stroke(points)``

    Parameters
    ----------
    points : numpy.ndarray
        Input stroke as an M-by-3 array. Each row contains an (x, y, z)
        coordinate triplet.

    Returns
    -------
    numpy.ndarray
        Flattened feature vector containing ``2 * N_POINTS`` values.
        With ``N_POINTS = 32``, the output has 64 values ordered as
        (x1, y1, x2, y2, ..., x32, y32).
    """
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
    output_dir = PROJECT_DIR / "preprocessed_digits"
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
