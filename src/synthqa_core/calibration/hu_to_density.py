
import numpy as np
from numpy.typing import ArrayLike, NDArray


DOSERAD_HU_DENSITY_CURVE = np.array(
    [
        [-1024, 1.200000e-03],
        [-999,  1.210000e-03],
        [-200,  8.043754e-01],
        [-199,  8.183035e-01],
        [-10,   1.006579e+00],
        [-9,    9.966749e-01],
        [120,   1.126553e+00],
        [121,   1.095097e+00],
        [3000,  3.027294e+00],
        [4000,  3.698428e+00],
    ],
    dtype=np.float64,
)


def hu_to_density(
    hu: ArrayLike,
    curve: NDArray = DOSERAD_HU_DENSITY_CURVE,
    clip: bool = True,
) -> NDArray:
    """
    Convert CT Hounsfield Units to mass density (g/cm3).

    Uses piecewise linear interpolation.

    The original calibration points, including their
    non-monotonic transitions, are preserved.

    Parameters
    ----------
    hu:
        Scalar or array of Hounsfield Units.
    curve:
        Nx2 array containing [HU, density] pairs.
    clip:
        Clip HU values to the calibration range.

    Returns
    -------
    np.ndarray
        Mass density in g/cm3.
    """
    curve = np.asarray(curve, dtype=np.float64)
    hu = np.asarray(hu, dtype=np.float64)

    if curve.ndim != 2 or curve.shape[1] != 2:
        raise ValueError("Calibration curve must have shape (N, 2).")

    if len(curve) < 2:
        raise ValueError("At least two calibration points are required.")

    x = curve[:, 0]
    y = curve[:, 1]

    if not np.all(np.diff(x) > 0):
        raise ValueError("HU calibration points must be strictly increasing.")

    if not np.all(np.isfinite(curve)):
        raise ValueError("Calibration curve contains non-finite values.")

    if clip:
        hu = np.clip(hu, x[0], x[-1])
    elif np.any((hu < x[0]) | (hu > x[-1])):
        raise ValueError("HU values outside calibration range.")

    return np.interp(hu, x, y)
