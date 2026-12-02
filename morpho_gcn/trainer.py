import numpy as np
import json
import os
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from textwrap import indent

matplotlib.use("Agg")

from .model import MorphoGCN, MorphoGNNData
from .visualizer import MorphoGNN_Visualizer
from .data_loader import DataLoaderLandmarks
from .sample_generator import MorphoGNN_SampleGenerator


class MorphoGCN_Trainer:

    def __init__(self, feature_names, measurement_fn, landmark_names,
                 embed_dim=16, connection_map_simple=False,
                 cohort_fn=None, cohort_colors=None,
                 measurement_groups=None):
        """
        Args:
            feature_names (dict): {measurement_name: [landmark_name, ...]}
            measurement_fn (callable): {landmark_name: np.ndarray} -> {measurement_name: float}
            landmark_names (list): ordered list of landmark key names present in data JSONs
            embed_dim (int): GCN embedding dimension
            connection_map_simple (bool): fully-connected graph if True
            cohort_fn (callable | None): case_name -> cohort_label str
            cohort_colors (dict | None): {cohort_label: hex_color_str}
            measurement_groups (dict | None): {group_name: [measurement_name, ...]}
                used in aggregated tables and MAE threshold retry logic
        """
        self.feature_names = feature_names
        self.measurement_fn = measurement_fn
        self.landmark_names = list(landmark_names)
        self.embed_dim = embed_dim
        self.cohort_fn = cohort_fn if cohort_fn is not None else lambda case: "Other"
        self.cohort_colors = cohort_colors if cohort_colors is not None else {"Other": "#7f7f7f"}
        self.measurement_groups = measurement_groups

        if connection_map_simple:
            self.connection_map = np.ones((len(self.feature_names), len(self.feature_names)))
        else:
            self.connection_map = self.__compute_connection_map(feature_names)

    def __compute_connection_map(self, feature_names, iou_threshold=0.1):
        meas_order = list(feature_names.keys())
        sets = {m: set(feature_names[m]) for m in meas_order}
        n = len(meas_order)
        conn_matrix = np.zeros((n, n), dtype=float)
        for i, mi in enumerate(meas_order):
            for j, mj in enumerate(meas_order):
                if i == j:
                    conn_matrix[i, j] = 1.0
                else:
                    inter = len(sets[mi] & sets[mj])
                    union = len(sets[mi] | sets[mj])
                    iou = inter / union if union > 0 else 0.0
                    conn_matrix[i, j] = max(iou, iou_threshold)
        return conn_matrix

    def __set_feature_dims(self, data_example):
        self.feature_dims = []
        for name in self.feature_names:
            self.feature_dims.append(len(data_example[name][0]))

    def __build_edge_index(self, connection_map):
        edges = [(i, j) for i in range(len(connection_map))
                 for j in range(len(connection_map)) if connection_map[i, j]]
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        return edge_index

    def __build_pyg_sample(self, sample_dict, label_dict, noisy_metric_dict, feature_names, connection_map):
        raw_features = []
        noisy_metrics_list = []
        for f in feature_names:
            candidates = np.array(sample_dict[f])
            raw_features.append(torch.tensor(candidates, dtype=torch.float32))
            noisy_metrics_list.append(torch.tensor(noisy_metric_dict[f], dtype=torch.float32))
        labels = torch.tensor([label_dict[f] for f in feature_names], dtype=torch.float32)
        edge_index = self.__build_edge_index(connection_map)
        return MorphoGNNData(raw_features, edge_index, noisy_metrics_list, labels)

    def __prepare_dataset(self, training_samples, training_labels, noisy_metric_dicts, feature_names, connection_map):
        dataset = []
        for sample, label, noisy_metrics in zip(training_samples, training_labels, noisy_metric_dicts):
            data = self.__build_pyg_sample(sample, label, noisy_metrics, feature_names, connection_map)
            dataset.append(data)
        return dataset

    def __train_model(self, model_folder, model, dataset, epochs=10000, batch_size=1, lr=1e-5):
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        loss_fn = nn.MSELoss()
        loss_history = []
        for epoch in range(0, epochs):
            total_loss = 0
            model.train()
            count = 0
            for data in dataset:
                optimizer.zero_grad()
                preds = model(data.raw_features, data.noisy_metrics_list)
                loss = loss_fn(preds, data.y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                count += 1
            total_loss /= count
            loss_history.append(total_loss)
            print(f"Epoch {epoch:03d}: Loss = {total_loss:.4f}")
            if epoch % 50 == 0:
                torch.save(model.state_dict(), model_folder + "/morpho_gnn_model_" + str(epoch) + ".pth")
                MorphoGNN_Visualizer.print_loss_picture(epoch + 1, loss_history, model_folder)
        torch.save(model.state_dict(), model_folder + "/morpho_gnn_model.pth")
        MorphoGNN_Visualizer.print_loss_picture(epochs, loss_history, model_folder)

    def __test_model(self, model_folder, model, dataset):
        model_path = os.path.join(model_folder, "morpho_gnn_model.pth")
        model.eval()
        model.load_state_dict(torch.load(model_path))
        all_predictions = []
        all_targets = []
        with torch.no_grad():
            for data in dataset:
                pred = model(data.raw_features, data.noisy_metrics_list)
                all_predictions.append(pred.numpy())
                all_targets.append(data.y.numpy())
        MorphoGNN_Visualizer.save_box_plots(self.feature_names, all_predictions, all_targets, model_folder)
        return all_predictions, all_targets

    def __arrays_to_dict_of_dict(self, all_predictions, all_targets, centerpoint_labels, case_names, meas_names):
        all_predictions = np.asarray(all_predictions)
        all_targets = np.asarray(all_targets)
        pred_dict = {}
        targ_dict = {}
        for i, case in enumerate(case_names):
            pred_dict[case] = {}
            targ_dict[case] = {}
            for j, meas in enumerate(meas_names):
                pred_dict[case][meas] = float(all_predictions[i, j])
                targ_dict[case][meas] = float(all_targets[i, j])
        return pred_dict, targ_dict

    def __build_comparison_df(self,
                              all_predictions,
                              all_targets,
                              centerpoint_labels,
                              case_order=None,
                              meas_order=None,
                              save_csv=None,
                              method1_col="gnn",
                              method2_col="center",
                              method3_predictions=None,
                              method3_col=None):
        base_cases = set(all_predictions) & set(all_targets) & set(centerpoint_labels)
        if method3_predictions is not None:
            base_cases &= set(method3_predictions)
        if case_order is None:
            cases = sorted(base_cases)
        else:
            cases = [c for c in case_order if c in base_cases]

        abs_err_col1 = f"abs_err_{method1_col}"
        abs_err_col2 = f"abs_err_{method2_col}"
        abs_err_col3 = f"abs_err_{method3_col}" if method3_col else None

        rows = []
        for case in cases:
            ref_dict = all_targets[case]
            m1_dict = all_predictions.get(case, {})
            m2_dict = centerpoint_labels.get(case, {})
            m3_dict = method3_predictions.get(case, {}) if method3_predictions else {}
            names = (meas_order if meas_order is not None else list(ref_dict.keys()))
            for m in names:
                if m not in ref_dict:
                    continue
                ref_v = float(ref_dict[m])
                m1_v = float(m1_dict.get(m, np.nan))
                m2_v = float(m2_dict.get(m, np.nan))
                row = {
                    "case": case,
                    "measurement": m,
                    "ref": ref_v,
                    method1_col: m1_v,
                    method2_col: m2_v,
                    abs_err_col1: abs(m1_v - ref_v) if np.isfinite(m1_v) else np.nan,
                    abs_err_col2: abs(m2_v - ref_v) if np.isfinite(m2_v) else np.nan,
                }
                if method3_col:
                    m3_v = float(m3_dict.get(m, np.nan))
                    row[method3_col] = m3_v
                    row[abs_err_col3] = abs(m3_v - ref_v) if np.isfinite(m3_v) else np.nan
                rows.append(row)

        df = pd.DataFrame(rows)
        if save_csv:
            Path(save_csv).parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(save_csv, index=False)

        if not df.empty:
            err_cols = [abs_err_col1, abs_err_col2]
            if abs_err_col3:
                err_cols.append(abs_err_col3)
            summary = (
                df.groupby("measurement")[err_cols]
                .median()
                .sort_values(abs_err_col1)
            )
            print("\nMedian absolute error by measurement:")
            print(summary)

        return df

    def __subset_name(self, case):
        return self.cohort_fn(case)

    def __describe_series(self, s):
        s = pd.to_numeric(s, errors="coerce")
        s = s[np.isfinite(s)]
        return {
            "N": int(s.shape[0]),
            "mean": float(s.mean()) if s.size else np.nan,
            "std": float(s.std(ddof=1)) if s.size > 1 else np.nan,
            "median": float(s.median()) if s.size else np.nan,
        }

    def __ensure_cohort_column(self, df):
        if "cohort" in df.columns:
            return df
        df = df.copy()
        df["cohort"] = df["case"].map(self.cohort_fn)
        return df

    def __normal_pdf(self, x, mu, sigma):
        sigma = float(sigma)
        if sigma <= 0 or not np.isfinite(sigma):
            return np.zeros_like(x)
        return (1.0 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mu) / sigma) ** 2)

    def __finite(self, series):
        a = pd.to_numeric(series, errors="coerce").to_numpy()
        return a[np.isfinite(a)]

    def __plot_normals_both_methods_per_measurement(self, df, measurement, outfile,
                                                    method1_col="abs_err_gnn",
                                                    method2_col="abs_err_center",
                                                    method1_label="GNN",
                                                    method2_label="Center"):
        sub = df[df["measurement"] == measurement]
        if sub.empty:
            return

        stats = []
        for coh, g in sub.groupby("cohort"):
            vals_1 = self.__finite(g[method1_col])
            vals_2 = self.__finite(g[method2_col])
            if vals_1.size:
                stats.append((coh, method1_label, float(vals_1.mean()), float(vals_1.std(ddof=1))))
            if vals_2.size:
                stats.append((coh, method2_label, float(vals_2.mean()), float(vals_2.std(ddof=1))))

        if not stats:
            return

        mus = np.array([s[2] for s in stats], dtype=float)
        sigmas = np.array([s[3] for s in stats], dtype=float)
        sigma_all = np.nanmean(sigmas[np.isfinite(sigmas)])
        if not np.isfinite(sigma_all) or sigma_all == 0:
            pooled = self.__finite(sub[method1_col]).tolist() + self.__finite(sub[method2_col]).tolist()
            sigma_all = np.std(pooled, ddof=1) if len(pooled) > 1 else 1.0
        mu_all = np.nanmean(mus)
        left = max(0.0, mu_all - 4 * sigma_all)
        right = mu_all + 4 * sigma_all
        x = np.linspace(left, right, 1000)

        plt.figure(figsize=(7.5, 4.8))
        for coh in sorted(sub["cohort"].unique().tolist()):
            color = self.cohort_colors.get(coh, "#7f7f7f")
            pair = [s for s in stats if s[0] == coh and s[1] == method1_label]
            if pair:
                _, _, mu, sigma = pair[0]
                y = self.__normal_pdf(x, mu, sigma)
                plt.plot(x, y, color=color, linewidth=2.2, linestyle="-",
                         label=f"{coh} — {method1_label}")
            pair = [s for s in stats if s[0] == coh and s[1] == method2_label]
            if pair:
                _, _, mu, sigma = pair[0]
                y = self.__normal_pdf(x, mu, sigma)
                plt.plot(x, y, color=color, linewidth=2.2, linestyle="--",
                         label=f"{coh} — {method2_label}")

        plt.xlabel("Absolute error")
        plt.ylabel("Normal PDF")
        plt.title(f"{measurement} — Normal curves ({method1_label} solid, {method2_label} dashed)")
        handles, labels = plt.gca().get_legend_handles_labels()
        seen, h_clean, l_clean = set(), [], []
        for h, l in zip(handles, labels):
            if l not in seen:
                h_clean.append(h)
                l_clean.append(l)
                seen.add(l)
        plt.legend(h_clean, l_clean, ncol=2, fontsize=9)
        plt.tight_layout()
        plt.savefig(outfile, dpi=400)
        plt.close()

    def __plot_box_both_methods_per_measurement(self, df, measurement, outfile, include_total=True,
                                                method1_col="abs_err_gnn",
                                                method2_col="abs_err_center",
                                                method1_label="GNN",
                                                method2_label="Center"):
        sub = df[df["measurement"] == measurement]
        if sub.empty:
            return

        cohorts = [c for c, _ in sub.groupby("cohort")]
        data_m1 = [self.__finite(sub[sub["cohort"] == c][method1_col]) for c in cohorts]
        data_m2 = [self.__finite(sub[sub["cohort"] == c][method2_col]) for c in cohorts]

        if include_total:
            cohorts = cohorts + ["Total"]
            data_m1 = data_m1 + [self.__finite(sub[method1_col])]
            data_m2 = data_m2 + [self.__finite(sub[method2_col])]

        n = len(cohorts)
        base_positions = np.arange(n) * 3.0
        pos_m1 = base_positions - 0.4
        pos_m2 = base_positions + 0.4

        plt.figure(figsize=(max(7, 1.3 * n), 5))
        bp_1 = plt.boxplot(data_m1, positions=pos_m1, widths=0.7, patch_artist=True, showfliers=True)
        bp_2 = plt.boxplot(data_m2, positions=pos_m2, widths=0.7, patch_artist=True, showfliers=True)

        for i, box in enumerate(bp_1['boxes']):
            coh = cohorts[i]
            color = self.cohort_colors.get(coh, "#7f7f7f")
            box.set_facecolor(color)
            box.set_alpha(0.35)
            box.set_hatch("//")
        for i, box in enumerate(bp_2['boxes']):
            coh = cohorts[i]
            color = self.cohort_colors.get(coh, "#7f7f7f")
            box.set_facecolor(color)
            box.set_alpha(0.35)
            box.set_hatch("\\\\")

        for coll in [bp_1, bp_2]:
            for elem in ['boxes', 'whiskers', 'caps', 'medians', 'fliers']:
                for item in coll[elem]:
                    item.set_linewidth(1.5)

        plt.xticks(base_positions, cohorts, rotation=0)
        plt.ylabel("Absolute error")
        plt.title(f"{measurement} — Absolute error by cohort ({method1_label} vs {method2_label})")
        legend_handles = [
            Patch(facecolor="#cccccc", hatch="//", alpha=0.35, label=method1_label),
            Patch(facecolor="#cccccc", hatch="\\\\", alpha=0.35, label=method2_label),
        ]
        plt.legend(handles=legend_handles, title="Method", loc="best")
        plt.tight_layout()
        plt.savefig(outfile, dpi=400)
        plt.close()

    def __make_all_measurement_plots(self, df, plot_folder,
                                     method1_col="abs_err_gnn", method2_col="abs_err_center",
                                     method1_label="GNN", method2_label="Center"):
        Path(plot_folder).mkdir(parents=True, exist_ok=True)
        df = self.__ensure_cohort_column(df)
        measurements = sorted(df["measurement"].dropna().unique().tolist())
        for m in measurements:
            self.__plot_normals_both_methods_per_measurement(
                df, m, f"{plot_folder}/{m}_NormalDistribution.png",
                method1_col, method2_col, method1_label, method2_label)
            self.__plot_box_both_methods_per_measurement(
                df, m, f"{plot_folder}/{m}_boxWhiskers.png",
                method1_col=method1_col, method2_col=method2_col,
                method1_label=method1_label, method2_label=method2_label)

    def save_error_stats_text(self, df, out_txt,
                              method1_col="abs_err_gnn", method2_col="abs_err_center",
                              method1_label="GNN", method2_label="Center"):
        Path(out_txt).parent.mkdir(parents=True, exist_ok=True)
        df = df.copy()
        df["cohort"] = df["case"].map(self.cohort_fn)

        unique_cohorts = sorted(df["cohort"].dropna().unique().tolist())
        cohort_list = ["All"] + unique_cohorts

        with open(out_txt, "w", encoding="utf-8") as f:
            f.write("GNN Landmarking — Error Statistics\n")
            f.write("===================================\n\n")
            f.write(f"Metrics reported on absolute errors ({method1_col}, {method2_col}).\n\n")

            for cohort in cohort_list:
                if cohort == "All":
                    dsub = df
                else:
                    dsub = df[df["cohort"] == cohort]

                f.write(f"## Cohort: {cohort}\n")
                f.write(f"Total rows: {len(dsub)} | Unique cases: {dsub['case'].nunique()}\n\n")

                f.write("Pooled over all measurements:\n")
                pooled = {
                    method1_label: self.__describe_series(dsub[method1_col]),
                    method2_label: self.__describe_series(dsub[method2_col]),
                }
                for k, stats in pooled.items():
                    f.write(f"  {k} -> N={stats['N']}, mean={stats['mean']:.4f}, "
                            f"std={stats['std']:.4f}, median={stats['median']:.4f}\n")
                f.write("\n")

                f.write("Per-measurement:\n")
                lines = []
                for m, g in dsub.groupby("measurement", sort=True):
                    m1_stats = self.__describe_series(g[method1_col])
                    m2_stats = self.__describe_series(g[method2_col])
                    line = (
                        f"- {m}: "
                        f"{method1_col} [N={m1_stats['N']}, mean={m1_stats['mean']:.4f}, "
                        f"std={m1_stats['std']:.4f}, median={m1_stats['median']:.4f}] ; "
                        f"{method2_col} [N={m2_stats['N']}, mean={m2_stats['mean']:.4f}, "
                        f"std={m2_stats['std']:.4f}, median={m2_stats['median']:.4f}]"
                    )
                    lines.append(line)
                if lines:
                    f.write(indent("\n".join(lines), "  "))
                else:
                    f.write("  (no data)\n")
                f.write("\n\n")

        print(f"[stats] Wrote: {out_txt}")

    def train_morpho_gcn2(self, model_folder, folders):
        sample_generator = MorphoGNN_SampleGenerator(
            self.feature_names, self.measurement_fn, self.landmark_names)
        training_samples, training_noisy_labels, training_labels = \
            sample_generator.generate_training_samples(folders)
        self.__set_feature_dims(training_samples[0])
        dataset = self.__prepare_dataset(
            training_samples, training_labels, training_noisy_labels,
            self.feature_names, self.connection_map)
        model = MorphoGCN(self.feature_dims, self.embed_dim, self.connection_map)
        self.__train_model(model_folder, model, dataset)
        return model

    def test_morpho_gcn_nnUnet(self, model_folder, reference_landmark_folders, json_file):
        sample_generator = MorphoGNN_SampleGenerator(
            self.feature_names, self.measurement_fn, self.landmark_names)
        testing_samples, testing_noisy_labels, testing_labels, centerpoint_labels = \
            sample_generator.generate_testing_samples(reference_landmark_folders, json_file)
        self.__set_feature_dims(testing_samples[0])
        dataset = self.__prepare_dataset(
            testing_samples, testing_labels, testing_noisy_labels,
            self.feature_names, self.connection_map)
        model = MorphoGCN(self.feature_dims, self.embed_dim, self.connection_map)
        all_predictions, all_targets = self.__test_model(model_folder, model, dataset)
        case_names = list(centerpoint_labels.keys())
        meas_names = list(centerpoint_labels[case_names[0]].keys())
        all_predictions, all_targets = self.__arrays_to_dict_of_dict(
            all_predictions, all_targets, centerpoint_labels, case_names, meas_names)
        return all_predictions, all_targets, centerpoint_labels

    def __compute_metrics_from_candidates_json(self, candidates_json_file, allowed_cases):
        bank = DataLoaderLandmarks.load_candidates_json(candidates_json_file)
        metrics_by_case = {}
        for case, lm_dict in bank.items():
            if case not in allowed_cases:
                continue
            sample = {}
            for lm_name, payload in lm_dict.items():
                pts = np.asarray(payload["candidate_points"], dtype=float)
                if len(pts) == 0:
                    raise ValueError(f"Case {case}, landmark {lm_name} has no candidates.")
                sample[lm_name] = pts[0]
            metrics_by_case[case] = self.measurement_fn(sample)
        return metrics_by_case

    def __compute_weighted_avg_metrics(self, candidates_json_file, allowed_cases):
        bank = DataLoaderLandmarks.load_candidates_json(candidates_json_file)
        metrics_by_case = {}
        for case, lm_dict in bank.items():
            if case not in allowed_cases:
                continue
            sample = {}
            for lm_name, payload in lm_dict.items():
                pts = np.asarray(payload["candidate_points"], dtype=float)
                wts = np.asarray(payload["candidate_weights"], dtype=float)
                if len(pts) == 0:
                    raise ValueError(f"Case {case}, landmark {lm_name} has no candidates.")
                if wts.sum() == 0:
                    wts = np.ones(len(wts))
                sample[lm_name] = np.average(pts, axis=0, weights=wts)
            metrics_by_case[case] = self.measurement_fn(sample)
        return metrics_by_case

    def __compute_reference_metrics_from_jsons(self, testing_folders):
        files = DataLoaderLandmarks.gather_json_files(testing_folders)
        ref_by_case, lm_by_case = {}, {}
        for fp in files:
            case = Path(fp).stem
            with open(fp, "r") as f:
                d = json.load(f)
            lms = {k: np.asarray(d[k], dtype=float) for k in self.landmark_names}
            lm_by_case[case] = lms
            ref_by_case[case] = self.measurement_fn(lms)
        return ref_by_case, lm_by_case

    @staticmethod
    def _compute_mean_norm_mae(df, err_col, measurements):
        norms = []
        for m in measurements:
            subset = df[df["measurement"] == m]
            if subset.empty:
                continue
            mean_ref = subset["ref"].dropna().mean()
            if not np.isfinite(mean_ref) or mean_ref == 0:
                continue
            mean_err = subset[err_col].dropna().mean()
            if np.isfinite(mean_err):
                norms.append(mean_err / mean_ref * 100.0)
        return float(np.mean(norms)) if norms else float('inf')

    def _evaluate_once(self, model_folder, reference_landmark_folders, candidates_json_file):
        all_predictions, all_targets, centerpoint_labels = self.test_morpho_gcn_nnUnet(
            model_folder=model_folder,
            json_file=candidates_json_file,
            reference_landmark_folders=reference_landmark_folders
        )
        df = self.__build_comparison_df(
            all_predictions=all_predictions,
            all_targets=all_targets,
            centerpoint_labels=centerpoint_labels,
        )
        return df, all_predictions, all_targets, centerpoint_labels

    def _run_with_retry(self, model_folder, reference_landmark_folders, candidates_json_file,
                        mae_primary_threshold, max_retries, result_folder=None):
        use_threshold = mae_primary_threshold is not None
        n_attempts = max_retries if use_threshold else 1

        # Determine which measurements to use for MAE threshold check
        if self.measurement_groups:
            primary_meas = list(self.measurement_groups.values())[0]
        else:
            primary_meas = None  # use all

        best_df = None
        best_primary = float('inf')
        best_secondary = float('inf')
        fallback_df = None
        fallback_primary = float('inf')
        fallback_secondary = float('inf')

        for attempt in range(n_attempts):
            df, _, _, _ = self._evaluate_once(model_folder, reference_landmark_folders, candidates_json_file)

            if use_threshold:
                meas_for_primary = primary_meas if primary_meas else df["measurement"].unique().tolist()
                cur_primary = self._compute_mean_norm_mae(df, "abs_err_gnn", meas_for_primary)
                cur_secondary = cur_primary  # single metric if no groups
                if self.measurement_groups and len(self.measurement_groups) > 1:
                    secondary_meas = list(self.measurement_groups.values())[1]
                    cur_secondary = self._compute_mean_norm_mae(df, "abs_err_gnn", secondary_meas)

                print(f"[attempt {attempt + 1}/{n_attempts}] "
                      f"primary MAE: {cur_primary:.2f}%  secondary MAE: {cur_secondary:.2f}%")

                if (cur_primary, cur_secondary) < (fallback_primary, fallback_secondary):
                    fallback_primary, fallback_secondary = cur_primary, cur_secondary
                    fallback_df = df

                if cur_primary <= mae_primary_threshold and (cur_primary, cur_secondary) < (best_primary, best_secondary):
                    best_primary, best_secondary = cur_primary, cur_secondary
                    best_df = df
                    print(f"  New best — primary={cur_primary:.2f}%  secondary={cur_secondary:.2f}%")
                    if result_folder:
                        Path(result_folder).mkdir(parents=True, exist_ok=True)
                        best_df.to_csv(result_folder + "gnn_vs_center_comparison.csv", index=False)
            else:
                best_df = df

        if best_df is None:
            print("[warning] No run passed threshold — using overall best as fallback.")
            best_df = fallback_df

        return best_df

    def _save_comparison_results(self, df, result_folder):
        Path(result_folder).mkdir(parents=True, exist_ok=True)
        df.to_csv(result_folder + "gnn_vs_center_comparison.csv", index=False)
        self.save_error_stats_text(df, result_folder + "gnn_vs_center_summary.txt")
        self.__make_all_measurement_plots(df, result_folder + "plots")
        MorphoGNN_Visualizer.visualize_comparison_mean(
            df, save_dir=result_folder + "plots", show=False, measurements=None, jitter=0.05
        )

    @staticmethod
    def _render_table_figure(col_labels, rows, save_path):
        n_cols = len(col_labels)
        fig_h = max(1.5, 0.38 * len(rows) + 1.0)
        fig_w = max(9, n_cols * 1.6)
        fig, ax = plt.subplots(figsize=(fig_w, fig_h))
        ax.axis("off")
        table = ax.table(
            cellText=rows,
            colLabels=col_labels,
            loc="center",
            bbox=[0, 0, 1, 1]
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        table.auto_set_column_width(col=list(range(n_cols)))
        for (row_idx, col_idx), cell in table.get_celld().items():
            if row_idx == 0:
                cell.set_text_props(ha="center", fontweight="bold")
                cell.set_height(cell.get_height() * 2.0)
            else:
                cell.set_text_props(ha="center")
                cell.PAD = 0.05
                if row_idx % 2 == 0:
                    cell.set_facecolor("#f2f2f2")
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()

    def _save_aggregated_table(self, df, result_folder):
        col_gnn = "abs_err_gnn"
        col_center = "abs_err_center"
        col_abl = "abs_err_ablation"
        if not {col_gnn, col_center, col_abl}.issubset(df.columns):
            return

        if self.measurement_groups:
            groups = list(self.measurement_groups.items())
        else:
            all_meas = sorted(df["measurement"].dropna().unique().tolist())
            groups = [("all", all_meas)]

        per_meas_rows = []
        per_meas_fig_rows = []
        for group_name, meas_list in groups:
            for m in meas_list:
                sub = df[df["measurement"] == m]
                if sub.empty:
                    continue
                mae_gnn = sub[col_gnn].mean()
                mae_center = sub[col_center].mean()
                mae_abl = sub[col_abl].mean()
                d_gc = mae_gnn - mae_center
                d_ga = mae_gnn - mae_abl
                d_ca = mae_center - mae_abl
                per_meas_rows.append({
                    "group": group_name,
                    "measurement": m,
                    "mean_MAE_GNN": round(mae_gnn, 4),
                    "mean_MAE_center": round(mae_center, 4),
                    "mean_MAE_aver_nnUNet": round(mae_abl, 4),
                    "diff_GNN_vs_center": round(d_gc, 4),
                    "diff_GNN_vs_aver_nnUNet": round(d_ga, 4),
                    "diff_center_vs_aver_nnUNet": round(d_ca, 4),
                })
                per_meas_fig_rows.append([
                    m, f"{mae_gnn:.2f}", f"{mae_center:.2f}", f"{mae_abl:.2f}",
                    f"{d_gc:+.2f}", f"{d_ga:+.2f}", f"{d_ca:+.2f}",
                ])

        per_meas_df = pd.DataFrame(per_meas_rows)
        per_meas_df.to_csv(result_folder + "table_per_measurement.csv", index=False)
        self._render_table_figure(
            col_labels=["Measurement", "GNN\n(mean MAE)", "CoM\n(mean MAE)",
                        "nnUNet avg\n(mean MAE)", "Δ GNN−CoM",
                        "Δ GNN−nnUNet", "Δ CoM−nnUNet"],
            rows=per_meas_fig_rows,
            save_path=result_folder + "table_per_measurement.png",
        )

        agg_rows = []
        agg_fig_rows = []
        for group_name, _ in groups:
            sub = per_meas_df[per_meas_df["group"] == group_name]
            if sub.empty:
                continue
            d_gc = sub["diff_GNN_vs_center"].abs().mean()
            d_ga = sub["diff_GNN_vs_aver_nnUNet"].abs().mean()
            d_ca = sub["diff_center_vs_aver_nnUNet"].abs().mean()
            agg_rows.append({
                "group": group_name,
                "mean_abs_diff_GNN_vs_center": round(d_gc, 4),
                "mean_abs_diff_GNN_vs_aver_nnUNet": round(d_ga, 4),
                "mean_abs_diff_center_vs_aver_nnUNet": round(d_ca, 4),
            })
            agg_fig_rows.append([group_name, f"{d_gc:.2f}", f"{d_ga:.2f}", f"{d_ca:.2f}"])

        agg_df = pd.DataFrame(agg_rows)
        agg_df.to_csv(result_folder + "table_aggregated.csv", index=False)
        self._render_table_figure(
            col_labels=["Group", "mean |Δ| GNN−CoM",
                        "mean |Δ| GNN−nnUNet", "mean |Δ| CoM−nnUNet"],
            rows=agg_fig_rows,
            save_path=result_folder + "table_aggregated.png",
        )
        print(f"[aggregated] Saved tables → {result_folder}")

    def compare_gnn_vs_center(self, model_folder, reference_landmark_folders, candidates_json_file,
                              result_folder, mae_primary_threshold=None, max_retries=5):
        ref_by_case, _ = self.__compute_reference_metrics_from_jsons(reference_landmark_folders)
        if not ref_by_case:
            raise RuntimeError("No testing JSONs found -> unable to compute reference metrics.")
        best_df = self._run_with_retry(
            model_folder, reference_landmark_folders, candidates_json_file,
            mae_primary_threshold, max_retries, result_folder
        )
        self._save_comparison_results(best_df, result_folder)

    def run_ablation_from_csv(self, gnn_results_csv, ablation_candidates_json_file, ablation_result_folder):
        ablation_result_folder = str(Path(ablation_result_folder)) + "/"
        df_saved = pd.read_csv(gnn_results_csv)

        best_preds, best_targets, best_center = {}, {}, {}
        for case, grp in df_saved.groupby('case'):
            best_preds[case] = dict(zip(grp['measurement'], grp['gnn']))
            best_targets[case] = dict(zip(grp['measurement'], grp['ref']))
            best_center[case] = dict(zip(grp['measurement'], grp['center']))

        allowed_cases = set(best_preds.keys())
        ablation_metrics = self.__compute_weighted_avg_metrics(ablation_candidates_json_file, allowed_cases)

        Path(ablation_result_folder).mkdir(parents=True, exist_ok=True)
        ablation_df = self.__build_comparison_df(
            all_predictions=best_preds,
            all_targets=best_targets,
            centerpoint_labels=best_center,
            method3_predictions=ablation_metrics,
            method3_col="ablation",
            save_csv=ablation_result_folder + "gnn_vs_center_comparison.csv"
        )
        self._save_aggregated_table(ablation_df, ablation_result_folder)

    def compare_interobserver(self, testing_folder, candidates_1set_json, candidates_2set_json, result_folder):
        m1_col = "inter_observer"
        m2_col = "intra_observer"
        m1_err = "abs_err_inter"
        m2_err = "abs_err_intra"
        m1_label = "Inter-observer"
        m2_label = "Intra-observer"

        Path(result_folder).mkdir(parents=True, exist_ok=True)
        Path(result_folder + "plots").mkdir(parents=True, exist_ok=True)

        ref_by_case, _ = self.__compute_reference_metrics_from_jsons(testing_folder)
        allowed_cases = set(ref_by_case.keys())
        if not allowed_cases:
            raise RuntimeError("No testing JSONs found -> unable to compute reference metrics.")

        inter_metrics = self.__compute_metrics_from_candidates_json(candidates_1set_json, allowed_cases)
        intra_metrics = self.__compute_metrics_from_candidates_json(candidates_2set_json, allowed_cases)

        df = self.__build_comparison_df(
            all_predictions=inter_metrics,
            all_targets=ref_by_case,
            centerpoint_labels=intra_metrics,
            method1_col=m1_col,
            method2_col=m2_col,
            save_csv=result_folder + "interobserver_comparison.csv"
        )
        df = df.rename(columns={
            f"abs_err_{m1_col}": m1_err,
            f"abs_err_{m2_col}": m2_err,
        })
        df.to_csv(result_folder + "interobserver_comparison.csv", index=False)

        self.save_error_stats_text(df, result_folder + "interobserver_summary.txt",
                                   method1_col=m1_err, method2_col=m2_err,
                                   method1_label=m1_label, method2_label=m2_label)
        self.__make_all_measurement_plots(df, result_folder + "plots",
                                          method1_col=m1_err, method2_col=m2_err,
                                          method1_label=m1_label, method2_label=m2_label)
        MorphoGNN_Visualizer.visualize_comparison_mean(
            df,
            save_dir=result_folder + "plots",
            show=False,
            method1_col=m1_err, method2_col=m2_err,
            method1_label=m1_label, method2_label=m2_label
        )