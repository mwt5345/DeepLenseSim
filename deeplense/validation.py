import numpy as np


class SimulationValidationError(ValueError):
    """Raised when a simulated image fails a numerical/physical sanity check."""


def validate_image(image):
    """
    Sanity-check a simulated lensing image before it is saved to disk.

    Catches the failure modes that otherwise silently corrupt a batch run:
    NaN/Inf pixels (unstable lens configuration), empty arrays, and
    constant/zero-variance images (a degenerate sim that produced no
    signal). Returns the image unchanged so it can be used inline.
    """
    image = np.asarray(image)

    if image.size == 0:
        raise SimulationValidationError("simulated image is empty")

    if np.isnan(image).any():
        raise SimulationValidationError("simulated image contains NaN values")

    if np.isinf(image).any():
        raise SimulationValidationError("simulated image contains Inf values")

    if np.all(image == image.flat[0]):
        raise SimulationValidationError(
            "simulated image has zero variance (constant image, likely a "
            "failed lens/source configuration)"
        )

    return image
