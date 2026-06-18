"""
Template: connect morpho_gcn to your own task.

Replace the three sections marked with TODO.
"""
import numpy as np
from morpho_gcn import MorphoGCN_Trainer, nnUnet_CandidatePointGenerator

# ── TODO 1: Your landmark names ──────────────────────────────────────────────
LANDMARK_NAMES = ["point_A", "point_B", "point_C"]  # replace with yours

# ── TODO 2: Your measurements ────────────────────────────────────────────────
# Dict: {measurement_name: [landmark_names_involved]}
MEASUREMENT_NAMES = {
    "distance_AB": ["point_A", "point_B"],
    "distance_BC": ["point_B", "point_C"],
}

# ── TODO 3: Your measurement function ────────────────────────────────────────
def measurement_fn(landmarks: dict) -> dict:
    """
    landmarks: {landmark_name: np.array([x, y, z])}
    returns:   {measurement_name: float}
    """
    a = landmarks["point_A"]
    b = landmarks["point_B"]
    c = landmarks["point_C"]
    return {
        "distance_AB": float(np.linalg.norm(a - b)),
        "distance_BC": float(np.linalg.norm(b - c)),
    }

# ── Build trainer (no changes needed below) ──────────────────────────────────
def make_trainer(**kwargs) -> MorphoGCN_Trainer:
    return MorphoGCN_Trainer(
        feature_names=MEASUREMENT_NAMES,
        measurement_fn=measurement_fn,
        landmark_names=LANDMARK_NAMES,
        **kwargs,
    )
