# morpho-gcn

Task-agnostic Graph Convolutional Network for morphometric landmark refinement.

A segmentation network (e.g. nnU-Net) gives a probability map per landmark. Instead of taking
one point per map (the centre of mass), the package takes several candidate points per landmark
and trains a GCN that combines them so that the **measurements between the landmarks**
(distances, angles, ...) come out right. The graph has one node per measurement; nodes are
connected when their measurements share landmarks (or all are connected, with
`connection_map_simple=True`).

The package knows nothing about the anatomy or the task: the landmark names, the measurements
and the function that computes them are passed in by the user.

## Installation

```
pip install git+https://github.com/kam-ibragimov/morpho-gcn.git
```

Dependencies (installed automatically): numpy, torch, torch-geometric, SimpleITK, pandas,
matplotlib, scipy. For development and tests:

```
pip install -e ".[dev]"
pytest
```

## What you provide

1. **Task definition**
   - `landmark_names`: ordered list, e.g. `["A", "B", "C"]`;
   - `feature_names`: `{measurement_name: [landmark names it depends on]}`; this defines the graph;
   - `measurement_fn(landmarks) -> {measurement_name: float}`, where `landmarks` is
     `{landmark_name: np.array([x, y, z])}`.
2. **Reference landmarks**: a folder with one `<case>.json` per case,
   `{"A": [x, y, z], "B": [x, y, z], ...}`. Separate folders for training and testing.
3. **Probability maps** of the test cases in nnU-Net output format: `<case>.npz` (key
   `probabilities`, shape `(classes, z, y, x)`, class 0 is background), `<case>.nii.gz` with the
   image geometry, and `dataset.json` with `"labels": {"background": 0, "A": 1, ...}`.

## Usage

```python
from morpho_gcn import MorphoGCN_Trainer, nnUnet_CandidatePointGenerator

# 1. candidate points from the probability maps
generator = nnUnet_CandidatePointGenerator(json_path="predictions/dataset.json",
                                           n_candidates=5, min_dist=1.0, threshold=0.1)
candidates = generator.extract_candidate_points("predictions")
generator.save_results(candidates, "work/landmark_candidates.json")

# 2. trainer for your task
trainer = MorphoGCN_Trainer(feature_names=MEASUREMENTS, measurement_fn=measurement_fn,
                            landmark_names=LANDMARK_NAMES)

# 3. training on the reference landmarks
trainer.train_morpho_gcn2("work", "data/training")

# 4. test: GNN vs centre of mass against the reference
trainer.compare_gnn_vs_center(model_folder="work", reference_landmark_folders="data/testing",
                              candidates_json_file="work/landmark_candidates.json",
                              result_folder="work/results/")
```

`result_folder` must end with a path separator. The test writes `gnn_vs_center_comparison.csv`
(per case and measurement: reference, GNN, centre of mass), `gnn_vs_center_summary.txt` and
summary tables and plots.

A complete runnable example on synthetic data (no real dataset needed):

```
python examples/basic_usage.py [work_folder]
```

To connect your own task, fill in the three TODO sections of
`examples/custom_adapter_template.py`.

Further analyses of a trained model:
- `MorphoGCN_Trainer.run_ablation_from_csv`: compare against another candidate set;
- `MorphoGCN_Trainer.compare_interobserver`: the same measurements between two observers;
- `CandidateRobustness.run_sweep`: robustness to noise added to the candidate points.

## Package layout

```
morpho_gcn/
  candidate_generator.py   candidate points from nnU-Net probability maps
  data_loader.py           reading reference and candidate JSON files
  sample_generator.py      training samples (perturbed reference landmarks) and test samples
  model.py                 the GCN
  trainer.py               training, testing, comparisons, result tables
  robustness.py            noise sweep over the candidate points
  visualizer.py            plots
examples/                  basic_usage.py, custom_adapter_template.py
tests/                     unit tests on synthetic data
```
