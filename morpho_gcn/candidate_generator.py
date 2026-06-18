import numpy as np
import json
import glob
import os
from pathlib import Path
import SimpleITK as sitk
from scipy.ndimage import center_of_mass


class nnUnet_CandidatePointGenerator:

    def __init__(self, json_path, n_candidates=5, min_dist=0.5, threshold=0.1, include_com=True):
        """
        n_candidates   : max number of peaks per landmark (besides COM)
        min_dist       : minimum separation distance in physical units
        threshold      : minimum prob to consider a peak
        include_com    : include center of mass candidate
        """
        self.n_candidates = int(n_candidates)
        self.threshold = float(threshold)
        self.include_com = bool(include_com)
        self.min_dist = min_dist
        self.landmark_ids, self.landmark_names = self.__load_label_names_from_json(json_path)

    def __load_label_names_from_json(self, json_path):
        with open(json_path, "r") as f:
            meta = json.load(f)
        labels = meta.get("labels", {})
        pairs = []
        for name, idx in labels.items():
            if name.lower() == "background" or idx == 0:
                continue
            pairs.append((idx, name))
        pairs.sort(key=lambda t: t[0])
        class_indices = [p[0] for p in pairs]
        class_names = [p[1] for p in pairs]
        return class_indices, class_names

    def __load_npz_array(self, file_path):
        with np.load(file_path, allow_pickle=True) as f:
            for k in ("softmax", "pred", "probs", "probabilities"):
                if k in f and isinstance(f[k], np.ndarray):
                    return f[k]
            for k in f.files:
                if isinstance(f[k], np.ndarray):
                    return f[k]
        raise ValueError("No ndarray found in NPZ")

    def __ensure_channel_first(self, arr):
        if arr.ndim == 4:
            return np.moveaxis(arr, -1, 0) if (arr.shape[0] > 10 * arr.shape[-1]) else arr
        raise ValueError(f"Expected 4D array, got {arr.shape}")

    def __from_npz_file(self, path, case_name):
        arr = self.__load_npz_array(path + '/' + case_name + '.npz')
        nii_image = sitk.ReadImage(path + '/' + case_name + '.nii.gz')
        resolution = nii_image.GetSpacing()[::-1]
        origin = nii_image.GetOrigin()[::-1]
        arr = arr[1:, :, :, :]
        return self.__extract_one_case(arr, resolution, origin)

    def __ellipsoid_mask(self, min_dist, spacing):
        dz, dy, dx = spacing
        rz = max(1, int(np.ceil(min_dist / dz)))
        ry = max(1, int(np.ceil(min_dist / dy)))
        rx = max(1, int(np.ceil(min_dist / dx)))
        z = np.arange(-rz, rz + 1)
        y = np.arange(-ry, ry + 1)
        x = np.arange(-rx, rx + 1)
        zz, yy, xx = np.meshgrid(z, y, x, indexing="ij")
        d2 = (zz * dz) ** 2 + (yy * dy) ** 2 + (xx * dx) ** 2
        mask = d2 <= (min_dist + 1e-9) ** 2
        return mask

    def __find_peaks_center_greedy(self, vol, N, min_dist, spacing_zyx=(1.0, 1.0, 1.0),
                                   start_frac=0.99,
                                   min_frac=0.10,
                                   decay=0.90,
                                   include_center_in_output=False):
        vol = np.asarray(vol, dtype=float)
        if vol.ndim != 3:
            raise ValueError("vol must be 3D (Z,Y,X)")

        vmax = float(np.nanmax(vol))
        if not np.isfinite(vmax):
            return np.empty((0, 3), int), np.empty((0,), float), np.nan

        dz, dy, dx = spacing_zyx
        min_d2 = float(min_dist) ** 2

        cz, cy, cx = center_of_mass(np.nan_to_num(vol, nan=0.0))
        com = np.array([cz, cy, cx], dtype=float)
        com_voxel = np.array([int(round(cz)), int(round(cy)), int(round(cx))], dtype=int)
        com_voxel = np.clip(com_voxel, [0, 0, 0], np.array(vol.shape) - 1)

        def d2_vox_zyx(a, b):
            return ((a[0] - b[0]) * dz) ** 2 + ((a[1] - b[1]) * dy) ** 2 + ((a[2] - b[2]) * dx) ** 2

        def select_from_mask(mask, want):
            zc, yc, xc = np.nonzero(mask)
            if zc.size == 0:
                return [], []
            coords = np.column_stack((zc, yc, xc))
            d2c = ((coords[:, 0] - com[0]) * dz) ** 2 + \
                  ((coords[:, 1] - com[1]) * dy) ** 2 + \
                  ((coords[:, 2] - com[2]) * dx) ** 2
            vals = vol[zc, yc, xc]
            order = np.lexsort((-vals, d2c))
            coords = coords[order]
            vals = vals[order]

            selected = []
            svals = []
            excl = [com_voxel.astype(int)]

            if include_center_in_output:
                selected.append(com_voxel.copy())
                svals.append(float(vol[tuple(com_voxel)]))
                if len(selected) == want:
                    return selected, svals

            for pt, v in zip(coords, vals):
                if include_center_in_output and np.array_equal(pt, com_voxel) \
                        and selected and np.array_equal(selected[0], com_voxel):
                    continue
                if all(d2_vox_zyx(pt, q) >= min_d2 for q in excl):
                    selected.append(pt)
                    svals.append(float(v))
                    excl.append(pt)
                    if len(selected) == want:
                        break

            return selected, svals

        frac = start_frac
        last_pts, last_vals, last_thr = [], [], vmax * start_frac
        while frac + 1e-12 >= min_frac:
            thr = vmax * frac
            mask = (vol >= thr)
            pts, vals = select_from_mask(mask, N)

            if len(pts) >= N:
                pts = np.array(pts, dtype=int)
                vals = np.array(vals, dtype=float)
                return pts[:, ::-1], vals

            if len(pts) > len(last_pts):
                last_pts, last_vals, last_thr = pts, vals, thr

            frac *= decay

        if last_pts:
            pts = np.array(last_pts, dtype=int)
            vals = np.array(last_vals, dtype=float)
            return pts[:, ::-1], vals

        return np.empty((0, 3), int), np.empty((0,), float)

    def __extract_one_case(self, probs, resolution, origin):
        probs = self.__ensure_channel_first(probs)
        C = probs.shape[0]

        result = {}
        for c in range(C):
            p = probs[c].astype(np.float32, copy=False)
            coords, prob = self.__find_peaks_center_greedy(
                p, self.n_candidates, self.min_dist, resolution,
                include_center_in_output=self.include_com)
            lm_name = self.landmark_names[self.landmark_ids[c] - 1]
            result[lm_name] = {
                'candidate_points': coords * np.asarray(resolution[::-1]) + origin[::-1],
                'candidate_weights': prob,
            }
        return result

    def extract_candidate_points(self, folder, pattern="*.npz"):
        out = {}
        for p in sorted(glob.glob(os.path.join(folder, pattern))):
            case_id = os.path.splitext(os.path.basename(p))[0]
            out[case_id] = self.__from_npz_file(folder, case_id)
            print('finished case ', case_id)
        return out

    def __sanitize(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, dict):
            return {k: self.__sanitize(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [self.__sanitize(v) for v in obj]
        return obj

    def save_results(self, all_cases_results, json_path):
        out = self.__sanitize(all_cases_results)
        Path(json_path).parent.mkdir(parents=True, exist_ok=True)
        with open(json_path, "w") as f:
            json.dump(out, f, indent=2)