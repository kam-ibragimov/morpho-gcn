"""Tests for MorphoGNN_SampleGenerator with synthetic landmarks and measurement_fn."""
import numpy as np
import pytest

from morpho_gcn.sample_generator import MorphoGNN_SampleGenerator

LANDMARK_NAMES = ["A", "B", "C"]

MEASUREMENT_NAMES = {
    "dist_AB": ["A", "B"],
    "dist_BC": ["B", "C"],
    "dist_AC": ["A", "C"],
}


def _measurement_fn(landmarks):
    a, b, c = landmarks["A"], landmarks["B"], landmarks["C"]
    return {
        "dist_AB": float(np.linalg.norm(a - b)),
        "dist_BC": float(np.linalg.norm(b - c)),
        "dist_AC": float(np.linalg.norm(a - c)),
    }


def _make_json_files(tmp_path, n=5):
    rng = np.random.default_rng(0)
    for i in range(n):
        data = {k: rng.standard_normal(3).tolist() for k in LANDMARK_NAMES}
        (tmp_path / f"case{i}.json").write_text(__import__("json").dumps(data))
    return str(tmp_path)


def test_generate_training_samples(tmp_path):
    folder = _make_json_files(tmp_path)
    gen = MorphoGNN_SampleGenerator(
        measurement_names=MEASUREMENT_NAMES,
        measurement_fn=_measurement_fn,
        landmark_names=LANDMARK_NAMES,
    )
    samples, noisy_labels, labels = gen.generate_training_samples(folder, num_samples=10)
    assert len(samples) == 5
    assert len(labels) == 5
    assert set(labels[0].keys()) == set(MEASUREMENT_NAMES.keys())
