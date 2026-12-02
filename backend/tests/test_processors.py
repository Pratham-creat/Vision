import numpy as np
import pytest
from skimage.color import deltaE_ciede2000, rgb2lab

from engine.perturbation.processors import PerturbationConfig, apply_perturbation


@pytest.fixture
def sample_image():
    rng = np.random.default_rng(7)
    return rng.integers(0, 256, size=(32, 40, 3), dtype=np.uint8)


@pytest.mark.parametrize("method", ["rgb", "chrominance", "combined"])
def test_rgb_methods_obey_per_channel_budget(sample_image, method):
    budget = 4.0
    output = apply_perturbation(
        sample_image,
        PerturbationConfig(method=method, budget=budget, iterations=5, seed=12),
    )
    delta = np.abs(output.astype(np.int16) - sample_image.astype(np.int16))
    assert delta.max() <= budget


def test_perceptual_method_obeys_per_pixel_delta_e_budget(sample_image):
    budget = 4.0
    output = apply_perturbation(
        sample_image,
        PerturbationConfig(method="perceptual", budget=budget, iterations=5, seed=12),
    )
    delta_e = deltaE_ciede2000(
        rgb2lab(sample_image.astype(np.float32) / 255.0),
        rgb2lab(output.astype(np.float32) / 255.0),
    )
    assert float(delta_e.max()) <= budget + 1e-5


@pytest.mark.parametrize("method", ["rgb", "chrominance", "perceptual", "combined"])
def test_zero_budget_returns_exact_copy(sample_image, method):
    output = apply_perturbation(
        sample_image, PerturbationConfig(method=method, budget=0, iterations=3)
    )
    np.testing.assert_array_equal(output, sample_image)
    assert output is not sample_image


@pytest.mark.parametrize("method", ["rgb", "chrominance", "perceptual", "combined"])
def test_output_is_deterministic(sample_image, method):
    config = PerturbationConfig(method=method, budget=4, iterations=3, seed=99)
    first = apply_perturbation(sample_image, config)
    second = apply_perturbation(sample_image, config)
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize(
    "config",
    [
        PerturbationConfig(method="invalid"),
        PerturbationConfig(budget=-1),
        PerturbationConfig(budget=33),
        PerturbationConfig(iterations=0),
        PerturbationConfig(iterations=201),
        PerturbationConfig(seed=-1),
    ],
)
def test_invalid_configuration_is_rejected(sample_image, config):
    with pytest.raises(ValueError):
        apply_perturbation(sample_image, config)


def test_invalid_image_is_rejected():
    with pytest.raises(ValueError):
        apply_perturbation(np.zeros((8, 8), dtype=np.uint8), PerturbationConfig())
