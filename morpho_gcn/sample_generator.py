import numpy as np
import json
import os
import time
from pathlib import Path

from .data_loader import DataLoaderLandmarks


class MorphoGNN_SampleGenerator:

    def __init__(self, measurement_names, measurement_fn, landmark_names,
                 feature_names=None):
        """
        Args:
            measurement_names (dict): {measurement_name: [landmark_name, ...]}
            measurement_fn (callable): takes {landmark_name: np.array([x,y,z])} -> {measurement_name: float}
            landmark_names (list): ordered list of landmark key names present in data JSONs
            feature_names (set): feature types to compute ('distances', 'angles', 'compactness', 'PCA')
        """
        if feature_names is None:
            feature_names = {"distances", "angles", "compactness", "PCA"}
        self.measurement_names = measurement_names
        self.measurement_fn = measurement_fn
        self.landmark_names = list(landmark_names)
        self.feature_names = feature_names

    def __cos_angle_ABC(self, A, B, C):
        BA = A - B
        BC = C - B
        cos_theta = np.dot(BA, BC) / (np.linalg.norm(BA) * np.linalg.norm(BC) + 1e-8)
        return cos_theta

    def __compute_compactness(self, points):
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("Input must be an array of shape (N, 3)")
        centroid = np.mean(points, axis=0)
        distances = np.linalg.norm(points - centroid, axis=1)
        return np.mean(distances)

    def __feature_list_for_measurement(self, measurement_name, candidate_points, metrics_dict):
        landmarks = self.measurement_names[measurement_name]
        all_samples = [candidate_points[lm] for lm in landmarks if lm in candidate_points]

        features = []

        features.append(metrics_dict[measurement_name])

        if 'distances' in self.feature_names and len(all_samples) >= 2:
            dists = []
            for i in range(0, len(all_samples) - 1):
                for j in range(i + 1, len(all_samples)):
                    one_dist = np.linalg.norm(all_samples[i] - all_samples[j])
                    dists.append(one_dist)
                    features.append(one_dist)
            features.append(np.mean(dists))

        if 'angles' in self.feature_names and len(all_samples) >= 3:
            for i in range(0, len(all_samples)):
                for j in range(0, len(all_samples) - 1):
                    for k in range(j + 1, len(all_samples)):
                        if (i == j) or (i == k):
                            continue
                        features.append(self.__cos_angle_ABC(all_samples[j], all_samples[i], all_samples[k]))

        if 'PCA' in self.feature_names and len(all_samples) >= 3:
            all_coords = np.asarray(all_samples)
            cov = np.cov(all_coords.T)
            eigvals = np.linalg.eigvalsh(cov)
            features.append(eigvals[-1])
            features.append(eigvals[-2])

        if 'compactness' in self.feature_names and len(all_samples) >= 2:
            features.append(self.__compute_compactness(np.array(all_samples)))

        return features

    def __generate_perturbed_landmarks(self, landmarks, num_samples, noise_std):
        perturbed_landmarks = []
        for _ in range(num_samples):
            sample = {}
            for key, points in landmarks.items():
                noise = np.random.normal(loc=0.0, scale=noise_std, size=points.shape)
                sample[key] = points + noise
            perturbed_landmarks.append(sample)
        return perturbed_landmarks

    def __generate_perturbed_landmarks_testing(self, candidate_points_for_case, num_samples):
        """
        Randomly sample landmark sets from candidate points with weights.

        Parameters
        ----------
        candidate_points_for_case : dict
            {landmark: {"candidate_points": (Ni,3), "candidate_weights": (Ni,)}}
        num_samples : int
            Number of sets to sample

        Returns
        -------
        sets : list of dict
            Each element is {landmark: (x,y,z)} for one sampled set
        """
        rng = np.random.default_rng()
        landmarks = list(candidate_points_for_case.keys())
        sets = []

        for _ in range(num_samples):
            sampled = {}
            for lm in landmarks:
                pts = candidate_points_for_case[lm]["candidate_points"]
                wts = candidate_points_for_case[lm]["candidate_weights"]

                # Normalize weights
                wts = np.asarray(wts, dtype=float)
                if wts.sum() <= 0:
                    probs = np.ones_like(wts) / len(wts)
                else:
                    probs = wts / wts.sum()

                idx = rng.choice(len(pts), p=probs)
                sampled[lm] = pts[idx]
            sets.append(sampled)

        return sets

    def generate_training_samples(self, folders, num_samples=25, noise_std=1.5):
        files = DataLoaderLandmarks.gather_json_files(folders)
        training_samples = []
        training_noisy_labels = []
        training_labels = []
        p = 0
        start_time = time.time()
        for fp in files:
            with open(fp, 'r') as f:
                data = json.load(f)
            landmarks = {k: np.array(data[k]) for k in self.landmark_names}
            ref_metrics = self.measurement_fn(landmarks)
            perturbed_landmarks = self.__generate_perturbed_landmarks(landmarks, num_samples, noise_std)
            one_sample = {}
            one_noisy_label = {}
            for key in self.measurement_names:
                one_sample[key] = []
                one_noisy_label[key] = []
            for sample in perturbed_landmarks:
                all_metrics = self.measurement_fn(sample)
                for key in self.measurement_names:
                    features_one = self.__feature_list_for_measurement(key, sample, all_metrics)
                    one_sample[key].append(features_one)
                    one_noisy_label[key].append(features_one[0])
            for key in self.measurement_names:
                one_sample[key] = np.asarray(one_sample[key])
                one_noisy_label[key] = np.asarray(one_noisy_label[key])
            training_samples.append(one_sample)
            training_noisy_labels.append(one_noisy_label)
            training_labels.append(ref_metrics.copy())
            p += 1
            if p % 10 == 0:
                end_time = time.time()
                print(f"Execution time: {end_time - start_time:.4f} seconds")
        return training_samples, training_noisy_labels, training_labels

    def __compute_centerpoint_metrics(self, candidates_json_file, allowed_cases):
        """
        For each allowed case, take the FIRST candidate point per landmark (the CoM),
        construct a landmark set, and compute metrics.
        """
        bank = DataLoaderLandmarks.load_candidates_json(candidates_json_file)
        center_by_case = {}

        for case, lm_dict in bank.items():
            if case not in allowed_cases:
                continue

            sample = {}
            for lm_name, payload in lm_dict.items():
                pts = np.asarray(payload["candidate_points"], dtype=float)
                if len(pts) == 0:
                    raise ValueError(f"Case {case}, landmark {lm_name} has no candidates.")
                sample[lm_name] = pts[0]  # FIRST candidate = center-of-mass

            center_by_case[case] = self.measurement_fn(sample)

        return center_by_case

    def generate_testing_samples(self, reference_landmark_folders, candidates_json_file, num_samples=25, noise_std=1.5):

        candidate_bank_data = DataLoaderLandmarks.load_candidates_json(candidates_json_file)
        files = DataLoaderLandmarks.gather_json_files(reference_landmark_folders)
        allowed = {}
        for fp in files:
            case = Path(fp).stem
            allowed[case] = fp

        testing_samples = []
        testing_noisy_labels = []
        testing_labels = []

        centerpoint_labels = self.__compute_centerpoint_metrics(candidates_json_file, allowed)

        start_time = time.time()
        count = 0
        for case_name, candidate_points_for_case in candidate_bank_data.items():
            if case_name not in allowed:
                continue

            with open(allowed[case_name], 'r') as f:
                data = json.load(f)
            landmarks_ref = {k: np.array(data[k]) for k in self.landmark_names}
            ref_metrics = self.measurement_fn(landmarks_ref)

            perturbed_landmarks = self.__generate_perturbed_landmarks_testing(candidate_points_for_case, num_samples)

            one_sample = {k: [] for k in self.measurement_names}
            one_noisy = {k: [] for k in self.measurement_names}
            for sample in perturbed_landmarks:
                all_metrics = self.measurement_fn(sample)
                for mname in self.measurement_names:
                    feats = self.__feature_list_for_measurement(mname, sample, all_metrics)
                    one_sample[mname].append(feats)
                    one_noisy[mname].append(feats[0])

            for mname in self.measurement_names:
                one_sample[mname] = np.asarray(one_sample[mname])
                one_noisy[mname] = np.asarray(one_noisy[mname])

            testing_samples.append(one_sample)
            testing_noisy_labels.append(one_noisy)
            testing_labels.append(ref_metrics.copy())

            count += 1
            if count % 10 == 0:
                print(f"[testing] processed {count} cases in {(time.time() - start_time):.1f}s")
        return testing_samples, testing_noisy_labels, testing_labels, centerpoint_labels