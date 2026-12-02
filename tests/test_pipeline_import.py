"""Smoke tests for the public pipeline API."""
import numpy as np

from synthqa_core import QAPipeline, BeamletQAResult
from synthqa_core.surrogates.perturbation import apply_model_a, apply_model_b


def test_public_imports():
    assert QAPipeline is not None
    assert BeamletQAResult is not None


def test_model_helpers_shape():
    hu = np.zeros((4, 4, 4), dtype=np.float32)
    a = apply_model_a(hu)
    b = apply_model_b(hu)
    assert a.shape == hu.shape
    assert b.shape == hu.shape
    assert np.all(a == 50.0)
