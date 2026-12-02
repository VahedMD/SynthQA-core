
"""Siddon ray traversal for 3-D voxel images.

Image arrays use NumPy ZYX ordering.
Physical coordinates, spacing, and origin use XYZ ordering in mm.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class SiddonGeometry:
    """Physical geometry of a 3-D voxel image."""

    shape_zyx: tuple[int, int, int]
    spacing_xyz: tuple[float, float, float]
    origin_xyz: tuple[float, float, float]
    direction: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.shape_zyx) != 3 or any(n <= 0 for n in self.shape_zyx):
            raise ValueError("shape_zyx must contain three positive dimensions.")

        if len(self.spacing_xyz) != 3 or any(s <= 0 for s in self.spacing_xyz):
            raise ValueError("spacing_xyz must contain three positive values.")

        if len(self.origin_xyz) != 3:
            raise ValueError("origin_xyz must contain three values.")

        if len(self.direction) != 9:
            raise ValueError("direction must contain nine values.")

        direction = np.asarray(self.direction, dtype=np.float64).reshape(3, 3)

        if not np.all(np.isfinite(direction)):
            raise ValueError("direction contains non-finite values.")

        if abs(np.linalg.det(direction)) < 1e-12:
            raise ValueError("direction matrix is singular.")

    @classmethod
    def from_metadata(cls, metadata: dict) -> "SiddonGeometry":
        """Construct geometry from synthqa_core image-loader metadata."""
        return cls(
            shape_zyx=tuple(metadata["shape_zyx"]),
            spacing_xyz=tuple(metadata["spacing_xyz"]),
            origin_xyz=tuple(metadata["origin_xyz"]),
            direction=tuple(metadata["direction"]),
        )

    @property
    def size_xyz(self) -> tuple[int, int, int]:
        z, y, x = self.shape_zyx
        return x, y, z

    @property
    def direction_matrix(self) -> FloatArray:
        return np.asarray(
            self.direction, dtype=np.float64
        ).reshape(3, 3)

    @property
    def spacing_vector(self) -> FloatArray:
        return np.asarray(self.spacing_xyz, dtype=np.float64)

    @property
    def origin_vector(self) -> FloatArray:
        return np.asarray(self.origin_xyz, dtype=np.float64)


@dataclass(frozen=True)
class SiddonSegments:
    """Voxel intersections for one finite ray."""

    indices_zyx: IntArray
    lengths_mm: FloatArray
    t_enter: float
    t_exit: float

    @property
    def n_segments(self) -> int:
        return len(self.lengths_mm)

    @property
    def total_length_mm(self) -> float:
        return float(np.sum(self.lengths_mm))


def _world_to_continuous_index(
    point_xyz: FloatArray,
    geometry: SiddonGeometry,
) -> FloatArray:
    """Convert physical XYZ coordinates to continuous XYZ indices."""
    local = np.linalg.solve(
        geometry.direction_matrix,
        point_xyz - geometry.origin_vector,
    )
    return local / geometry.spacing_vector


def siddon_traverse(
    start_xyz_mm,
    end_xyz_mm,
    geometry: SiddonGeometry,
) -> SiddonSegments:
    """Traverse a finite physical ray through a voxel image.

    Voxel centers have integer continuous-index coordinates.
    Voxel boundaries are therefore at half-integer coordinates.

    Parameters
    ----------
    start_xyz_mm, end_xyz_mm:
        Physical XYZ ray endpoints in mm.
    geometry:
        Image geometry, including origin, spacing, direction and shape.

    Returns
    -------
    SiddonSegments:
        Intersected voxel indices in ZYX order and path lengths in mm.
        Segments outside the image are excluded.
    """
    start = np.asarray(start_xyz_mm, dtype=np.float64)
    end = np.asarray(end_xyz_mm, dtype=np.float64)

    if start.shape != (3,) or end.shape != (3,):
        raise ValueError("Ray endpoints must each contain three coordinates.")

    if not np.all(np.isfinite(start)) or not np.all(np.isfinite(end)):
        raise ValueError("Ray endpoints must be finite.")

    ray_length = float(np.linalg.norm(end - start))
    if ray_length <= 0:
        raise ValueError("Ray endpoints must not be identical.")

    # Transform the ray into continuous image-index coordinates.
    p0 = _world_to_continuous_index(start, geometry)
    p1 = _world_to_continuous_index(end, geometry)
    direction = p1 - p0

    size_xyz = np.asarray(geometry.size_xyz, dtype=np.float64)

    # Image boundaries: [-0.5, size - 0.5] in each index dimension.
    lower = np.full(3, -0.5, dtype=np.float64)
    upper = size_xyz - 0.5

    t_enter = 0.0
    t_exit = 1.0
    eps = 1e-12

    # Slab intersection with the image bounding box.
    for axis in range(3):
        if abs(direction[axis]) < eps:
            if p0[axis] < lower[axis] or p0[axis] > upper[axis]:
                return SiddonSegments(
                    np.empty((0, 3), dtype=np.int64),
                    np.empty(0, dtype=np.float64),
                    0.0,
                    0.0,
                )
            continue

        ta = (lower[axis] - p0[axis]) / direction[axis]
        tb = (upper[axis] - p0[axis]) / direction[axis]

        t_enter = max(t_enter, min(ta, tb))
        t_exit = min(t_exit, max(ta, tb))

    if t_exit - t_enter <= eps:
        return SiddonSegments(
            np.empty((0, 3), dtype=np.int64),
            np.empty(0, dtype=np.float64),
            float(t_enter),
            float(t_exit),
        )

    # Collect all ray crossings of voxel boundary planes.
    crossings = [t_enter, t_exit]

    for axis in range(3):
        if abs(direction[axis]) < eps:
            continue

        planes = np.arange(
            0, int(size_xyz[axis]) + 1, dtype=np.float64
        ) - 0.5

        t_values = (planes - p0[axis]) / direction[axis]
        valid = (
            (t_values > t_enter + eps)
            & (t_values < t_exit - eps)
        )
        crossings.extend(t_values[valid].tolist())

    # Sort and merge numerically coincident crossings (e.g. at edges).
    crossings = np.sort(np.asarray(crossings, dtype=np.float64))

    unique_t = [float(crossings[0])]
    for value in crossings[1:]:
        if value - unique_t[-1] > eps:
            unique_t.append(float(value))

    t_values = np.asarray(unique_t, dtype=np.float64)

    segment_lengths = np.diff(t_values) * ray_length
    midpoints = 0.5 * (t_values[:-1] + t_values[1:])
    midpoint_indices = p0[None, :] + midpoints[:, None] * direction[None, :]

    # Continuous XYZ index -> integer voxel XYZ -> NumPy ZYX.
    voxel_xyz = np.floor(midpoint_indices + 0.5).astype(np.int64)

    # Guard against floating-point excursions at image boundaries.
    voxel_xyz = np.clip(voxel_xyz, 0, size_xyz.astype(np.int64) - 1)
    indices_zyx = voxel_xyz[:, ::-1].copy()

    valid_segments = segment_lengths > 0.0

    return SiddonSegments(
        indices_zyx=indices_zyx[valid_segments],
        lengths_mm=segment_lengths[valid_segments],
        t_enter=float(t_enter),
        t_exit=float(t_exit),
    )


def integrate_voxel_values(
    image_zyx: np.ndarray,
    segments: SiddonSegments,
) -> float:
    """Integrate a piecewise-constant voxel quantity along a ray.

    For SPR input, the result is WEPL in mm.
    """
    image = np.asarray(image_zyx)

    if image.ndim != 3:
        raise ValueError("image_zyx must be a 3-D array.")

    if segments.n_segments == 0:
        return 0.0

    voxel_values = image[
        segments.indices_zyx[:, 0],
        segments.indices_zyx[:, 1],
        segments.indices_zyx[:, 2],
    ]

    if not np.all(np.isfinite(voxel_values)):
        raise ValueError("Intersected voxels contain non-finite values.")

    return float(np.dot(voxel_values, segments.lengths_mm))
