import json
import os
import numpy as np
from pathlib import Path


class DataLoaderLandmarks:

    @staticmethod
    def load_candidates_json(json_file):
        """
        Accepts:
          - JSON shaped like:
            { "CASE": { "R_land": {"candidate_points":[[x,y,z],...],
                                   "candidate_weights":[w,...]}, ... } }
        Returns a normalized dict: {case: {landmark: {"candidate_points": np.ndarray (N,3),
                                                     "candidate_weights": np.ndarray (N,)}}}
        """

        def _norm_case_dict(case_dict):
            out = {}
            for lm, d in case_dict.items():
                pts = np.asarray(d.get("candidate_points"), dtype=float)
                wts = np.asarray(d.get("candidate_weights", [1.0]*len(pts)), dtype=float)
                out[lm] = {"candidate_points": pts, "candidate_weights": wts}
            return out

        data = json.loads(Path(json_file).read_text())
        norm = {case: _norm_case_dict(ld) for case, ld in data.items()}
        return norm

    @staticmethod
    def gather_json_files(folders):
        files = []
        for name in os.listdir(folders):
            if name.endswith('.json'):
                files.append(os.path.join(folders, name))
        return files