"""
Example: how to use morpho_gcn for the aortic valve project.

This file shows the project-specific adapter pattern — the only code
you need to write to connect morpho_gcn to your own task.
"""
from morpho_gcn import MorphoGCN_Trainer, nnUnet_CandidatePointGenerator, CandidateRobustness

# ── 1. Define your landmarks ────────────────────────────────────────────────
LANDMARK_NAMES = ["R", "L", "N", "RLC", "RNC", "LNC"]

# ── 2. Define your measurement function ─────────────────────────────────────
# Takes:  {landmark_name: np.array([x, y, z])}
# Returns: {measurement_name: float}
#
# Replace this with your own geometry / domain logic.
def measurement_fn(landmarks):
    from models.landmarking_heart import landmarking_computeMeasurements_simplified
    return landmarking_computeMeasurements_simplified(landmarks).get_all_metrics()


MEASUREMENT_NAMES = None  # set at runtime:
# from models.landmarking_heart import landmarking_computeMeasurements_simplified
# MEASUREMENT_NAMES = landmarking_computeMeasurements_simplified.get_measurement_names()

# ── 3. Optional: cohort coloring for plots ───────────────────────────────────
COHORT_COLORS = {
    "German":             "#1f77b4",
    "Slovenian norm":     "#ff7f0e",
    "Slovenian pathology":"#2ca02c",
    "Other":              "#7f7f7f",
}

def cohort_fn(case: str) -> str:
    if case.startswith("g"): return "German"
    if case.startswith("n"): return "Slovenian norm"
    if case.startswith("p"): return "Slovenian pathology"
    return "Other"

# ── 4. Build trainer ─────────────────────────────────────────────────────────
def make_trainer(**kwargs) -> MorphoGCN_Trainer:
    return MorphoGCN_Trainer(
        feature_names=MEASUREMENT_NAMES,
        measurement_fn=measurement_fn,
        landmark_names=LANDMARK_NAMES,
        cohort_fn=cohort_fn,
        cohort_colors=COHORT_COLORS,
        **kwargs,
    )

# ── 5. Usage example ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    GNN_FOLDER   = "/path/to/gnn_folder"
    NNUNET_FOLDER = "/path/to/nnUNet_test/DatasetXXX_Name"

    # Generate candidate points from nnUNet predictions
    generator = nnUnet_CandidatePointGenerator(
        json_path=f"{NNUNET_FOLDER}/dataset.json",
        n_candidates=5,
        min_dist=1.0,
        threshold=0.15,
        include_com=True,
    )
    results = generator.extract_candidate_points(NNUNET_FOLDER)
    generator.save_results(results, f"{GNN_FOLDER}/landmark_candidates.json")

    # Train
    trainer = make_trainer()
    trainer.train_morpho_gcn2(GNN_FOLDER, f"{GNN_FOLDER}/data/training")

    # Test
    trainer.compare_gnn_vs_center(
        model_folder=GNN_FOLDER,
        reference_landmark_folders=f"{GNN_FOLDER}/data/testing",
        candidates_json_file=f"{GNN_FOLDER}/landmark_candidates.json",
        result_folder=f"{GNN_FOLDER}/results/",
    )
