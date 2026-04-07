import numpy as np

from laroc_chart.color_correction import apply_linear_transform, fit_linear_color_transform


def test_fit_linear_color_transform_returns_matrix() -> None:
    observed = np.array(
        [
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
            [0.7, 0.8, 0.9],
            [0.2, 0.3, 0.4],
        ],
        dtype=np.float32,
    )
    reference = observed.copy()
    transform = fit_linear_color_transform(observed, reference)
    assert transform.shape == (4, 3)


def test_apply_linear_transform_identity() -> None:
    image = np.array([[[0.25, 0.5, 0.75]]], dtype=np.float32)
    identity = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    corrected = apply_linear_transform(image, identity)
    assert np.allclose(corrected, image)
