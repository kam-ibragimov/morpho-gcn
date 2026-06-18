import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from pathlib import Path

matplotlib.use("Agg")

_DEFAULT_COHORT_COLORS = {"Other": "#7f7f7f"}


class MorphoGNN_Visualizer():

    def print_loss_picture(epochs, loss_history, folder):
        plt.figure()
        plt.plot(range(epochs), loss_history, label="Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training Loss Curve")
        plt.legend()
        plt.grid(True)
        plt.savefig(folder + "/loss_curve.png")
        print("Loss curve saved to loss_curve.png")
        plt.close()

    def save_box_plots(feature_names, all_predictions, all_targets, result_folder):
        metr_names = list(feature_names.keys())
        errors = [[] for _ in range(len(metr_names))]
        for preds, targets in zip(all_predictions, all_targets):
            for i, (p, t) in enumerate(zip(preds, targets)):
                errors[i].append(abs(p - t))

        plt.figure(figsize=(12, 6))
        plt.boxplot(errors, labels=metr_names, showfliers=False)
        plt.xticks(rotation=45, ha='right')
        plt.ylabel('Absolute Error')
        plt.title('Prediction Errors per Measurement')
        plt.tight_layout()
        plt.savefig(result_folder + "/error_boxplot.png")
        print("Error boxplot saved to error_boxplot.png")

    def visualize_comparison_mean(df, save_dir=None, show=False, measurements=None, jitter=0.0,
                                  method1_col="abs_err_gnn", method2_col="abs_err_center",
                                  method1_label="GNN", method2_label="Center"):
        """
        Visualize method1 vs method2 from the tidy dataframe (mean absolute error bars).

        Expected df columns:
          ['case','measurement','ref', method1_col, method2_col]
        """
        if df.empty:
            print("visualize_comparison: dataframe is empty; nothing to plot.")
            return

        if measurements is not None:
            df = df[df["measurement"].isin(measurements)].copy()

        if save_dir:
            Path(save_dir).mkdir(parents=True, exist_ok=True)

        agg = (
            df.replace([np.inf, -np.inf], np.nan)
            .dropna(subset=[method1_col, method2_col], how="all")
            .groupby("measurement")[[method1_col, method2_col]]
            .mean()
            .sort_values(method1_col)
        )
        if not agg.empty:
            fig = plt.figure(figsize=(max(6, 0.6 * len(agg)), 4))
            ax = fig.add_subplot(111)
            x = np.arange(len(agg))
            ax.bar(x - 0.2, agg[method1_col].to_numpy(), width=0.4, label=method1_label)
            ax.bar(x + 0.2, agg[method2_col].to_numpy(), width=0.4, label=method2_label)
            ax.set_xticks(x)
            ax.set_xticklabels(agg.index, rotation=45, ha="right")
            ax.set_ylabel("Mean absolute error")
            ax.set_title("Mean absolute error by measurement")
            ax.legend()
            ax.grid(True, axis="y", linestyle=":")
            if save_dir:
                fig.savefig(Path(save_dir) / "mean_abs_error_bars.png", dpi=150, bbox_inches="tight")
            if show:
                plt.show()
            else:
                plt.close(fig)