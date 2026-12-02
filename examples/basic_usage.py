"""
Basic usage of morpho_gcn on synthetic data.

Shows the whole cycle of the package without any real dataset:
  1. synthetic data: reference landmarks (JSON) and nnU-Net-like probability maps (.npz + .nii.gz);
  2. candidate points from the probability maps (nnUnet_CandidatePointGenerator);
  3. training of the GCN on the reference landmarks (MorphoGCN_Trainer.train_morpho_gcn2);
  4. test: GNN vs center of mass against the reference (MorphoGCN_Trainer.compare_gnn_vs_center).

The task is deliberately simple: three landmarks A, B, C of a triangle, measurements are
the three side lengths and the angle at B.

Run:  python examples/basic_usage.py [work_folder]
Training runs the fixed number of epochs set in the package, so it takes a while.
"""
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from morpho_gcn import MorphoGCN_Trainer, nnUnet_CandidatePointGenerator

# ── Task definition: landmarks, measurements, measurement function ───────────
LANDMARK_NAMES = ["A", "B", "C"]

# {measurement_name: [landmarks it depends on]} — defines the graph of the GCN
MEASUREMENT_NAMES = {
    "dist_AB": ["A", "B"],
    "dist_BC": ["B", "C"],
    "dist_AC": ["A", "C"],
    "angle_B": ["A", "B", "C"],
}


def measurement_fn(landmarks):
    """{landmark_name: np.array([x, y, z])} -> {measurement_name: float}"""
    a, b, c = (np.asarray(landmarks[k], dtype=float) for k in LANDMARK_NAMES)
    ba, bc = a - b, c - b
    cos_b = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    return {
        "dist_AB": float(np.linalg.norm(a - b)),
        "dist_BC": float(np.linalg.norm(b - c)),
        "dist_AC": float(np.linalg.norm(a - c)),
        "angle_B": float(np.degrees(np.arccos(np.clip(cos_b, -1.0, 1.0)))),
    }


# ── Synthetic data ───────────────────────────────────────────────────────────
VOLUME_SHAPE = (40, 40, 40)            # z, y, x; spacing 1, origin 0 -> voxel index = world coordinate
BASE_TRIANGLE = np.array([[12.0, 12.0, 20.0],   # A (x, y, z)
                          [28.0, 14.0, 20.0],   # B
                          [20.0, 28.0, 20.0]])  # C


def random_landmarks(rng):
    """Base triangle with random shape variation."""
    points = BASE_TRIANGLE + rng.normal(0.0, 1.5, size=BASE_TRIANGLE.shape)
    return {name: points[i] for i, name in enumerate(LANDMARK_NAMES)}


def probability_map(center_xyz, rng):
    """Gaussian blob around a slightly shifted center: imitates an uncertain network prediction."""
    shifted = np.asarray(center_xyz) + rng.normal(0.0, 1.0, size=3)
    z, y, x = np.indices(VOLUME_SHAPE)
    d2 = (x - shifted[0]) ** 2 + (y - shifted[1]) ** 2 + (z - shifted[2]) ** 2
    return np.exp(-d2 / (2 * 2.0 ** 2)).astype(np.float32)


def save_json(path, landmarks):
    path.write_text(json.dumps({k: np.asarray(v).tolist() for k, v in landmarks.items()}))


def make_synthetic_data(work, n_train=8, n_test=3, seed=0):
    rng = np.random.default_rng(seed)
    train_folder = work / "data" / "training"
    test_folder = work / "data" / "testing"
    pred_folder = work / "predictions"
    for folder in (train_folder, test_folder, pred_folder):
        folder.mkdir(parents=True, exist_ok=True)

    # training: reference landmarks only
    for i in range(n_train):
        save_json(train_folder / f"train{i}.json", random_landmarks(rng))

    # testing: reference landmarks + probability maps in nnU-Net output format
    labels = {"background": 0, **{name: i + 1 for i, name in enumerate(LANDMARK_NAMES)}}
    (pred_folder / "dataset.json").write_text(json.dumps({"labels": labels}))
    for i in range(n_test):
        case = f"test{i}"
        landmarks = random_landmarks(rng)
        save_json(test_folder / f"{case}.json", landmarks)
        maps = [probability_map(landmarks[name], rng) for name in LANDMARK_NAMES]
        background = 1.0 - np.max(maps, axis=0)
        np.savez_compressed(pred_folder / f"{case}.npz", probabilities=np.stack([background, *maps]))
        sitk.WriteImage(sitk.GetImageFromArray(np.zeros(VOLUME_SHAPE, dtype=np.uint8)),
                        str(pred_folder / f"{case}.nii.gz"))
    return train_folder, test_folder, pred_folder


# ── Package usage ────────────────────────────────────────────────────────────
def main(work):
    work.mkdir(parents=True, exist_ok=True)
    train_folder, test_folder, pred_folder = make_synthetic_data(work)

    # 1. candidate points from the probability maps
    generator = nnUnet_CandidatePointGenerator(
        json_path=str(pred_folder / "dataset.json"),
        n_candidates=5,
        min_dist=1.0,
        threshold=0.1,
        include_com=True,
    )
    candidates = generator.extract_candidate_points(str(pred_folder))
    candidates_json = work / "landmark_candidates.json"
    generator.save_results(candidates, str(candidates_json))

    # 2. trainer for this task
    trainer = MorphoGCN_Trainer(
        feature_names=MEASUREMENT_NAMES,
        measurement_fn=measurement_fn,
        landmark_names=LANDMARK_NAMES,
    )

    # 3. training on the reference landmarks
    trainer.train_morpho_gcn2(str(work), str(train_folder))

    # 4. test: GNN vs center of mass against the reference
    trainer.compare_gnn_vs_center(
        model_folder=str(work),
        reference_landmark_folders=str(test_folder),
        candidates_json_file=str(candidates_json),
        result_folder=str(work / "results") + "/",
    )
    print(f"Results: {work / 'results'}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("morpho_gcn_example"))
