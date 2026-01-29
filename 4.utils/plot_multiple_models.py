import argparse
import csv
import math
import string
import sys
from pathlib import Path
import matplotlib.pyplot as plt

DEFAULT_CSVS = [
    "5.results/gpt5.2/shid/ki67_results.csv",
    "5.results/gpt5.1/shid/ki67_results.csv",
    "5.results/gpt5-mini/shid/ki67_results.csv",
    "5.results/gpt5-nano/shid/ki67_results.csv",
    "5.results/gemini3-pro/shid/ki67_results.csv",
    "5.results/grok-4-0709/shid/ki67_results.csv",
    "5.results/haiku4-5/shid/ki67_results.csv",
    "5.results/Qwen3-VL-32B/shid/ki67_results.csv",
    "5.results/gemma3_27b/shid/ki67_results.csv",
]

def load_data(csv_path: Path):
    y_true, y_pred = [], []
    with csv_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                y_true.append(float(row["true"]))
                y_pred.append(float(row["predicted"]))
            except (KeyError, ValueError):
                continue
    return y_true, y_pred

def plot_models(csv_paths, rows: int | None, cols: int | None, out_path: Path) -> None:
    n = len(csv_paths)

    if rows is None and cols is None:
        cols = min(4, n)
        rows = math.ceil(n / cols)
    elif rows is None:                      
        rows = math.ceil(n / cols)
    elif cols is None:                      
        cols = math.ceil(n / rows)

    if rows * cols < n:
        sys.exit(f"[ERROR] grid {rows}×{cols} cannot fit {n} plots")

    fig, axes = plt.subplots(rows, cols, figsize=(6.5 * cols, 6.5 * rows), constrained_layout=False)
    fig.subplots_adjust(
                        left   = 0.10,  
                        right  = 0.99,  
                        top    = 0.88,  
                        bottom = 0.20,  
                        wspace = 0.02,  
                        hspace = 0.02)  
    if rows == 1 and cols == 1:
        axes = [[axes]]
    elif rows == 1:
        axes = [axes]
    elif cols == 1:
        axes = [[ax] for ax in axes]
    letters = string.ascii_uppercase

    for idx, csv_file in enumerate(csv_paths):
        r, c = divmod(idx, cols)
        ax = axes[r][c]
        y_true, y_pred = load_data(Path(csv_file))

        ax.scatter(y_true, y_pred, marker="x")
        ax.plot([0, 100], [0, 100], color="gray", linewidth=1)
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlabel("Actual Ki-67 [%]", fontsize=42)
        if idx == 0:
            ax.set_ylabel("Predicted Ki-67 [%]", fontsize=42)
        else:
            ax.set_ylabel("")
        ax.set_xlim(-5, 105)
        ax.set_ylim(-5, 105)
        ax.set_xticks([0, 16, 30, 100])
        ax.set_yticks([0, 16, 30, 100])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.tick_params(axis="both", labelsize=28)

        ax.set_title(letters[idx], loc="center", fontsize=50, fontweight="bold")

    for j in range(n, rows * cols):
        r, c = divmod(j, cols)
        axes[r][c].set_visible(False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, format="pdf")
    print(f"[DONE] plot saved → {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="plot_multiple_models",
        description="Grid scatter-plot comparison of multiple ki67_results.csv files.",
        add_help=False,
    )
    parser.add_argument("csvs", nargs="*", help="Paths to ki67_results.csv files")
    parser.add_argument("--rows", type=int, help="number of subplot rows")
    parser.add_argument("--cols", type=int, help="number of subplot columns")
    parser.add_argument("--out", default="5.results/ki67_comparison_plot.pdf",
                        help="output PDF path")
    parser.add_argument("-h", "--help", action="help", default=argparse.SUPPRESS)

    args = parser.parse_args()

    csv_list = args.csvs or DEFAULT_CSVS

    if args.csvs == []:
        print(
            "Usage:\n"
            "  python 4.utils/plot_multiple_models.py <csv1> [<csv2> ...] "
            "[--rows N] [--cols M] [--out <output.pdf>]\n"
            "Example (BCData – 8 runs in a 1x8 grid):\n\n"
            "BCData:\n"
            "python 4.utils/plot_multiple_models.py "
            "5.results/gpt5.2/bcdata/ki67_results.csv "
            "5.results/gemini3-pro/bcdata/ki67_results.csv "
            "5.results/grok-4-0709/bcdata/ki67_results.csv "
            "5.results/haiku4-5/bcdata/ki67_results.csv "
            "5.results/Qwen3-VL-32B/bcdata/ki67_results.csv "
            "5.results/gemma3_27b/bcdata/ki67_results.csv "
            "5.results/qwen2.5vl_32b/bcdata/ki67_results.csv "
            "5.results/llava-llama3_8b/bcdata/ki67_results.csv "
            "--rows 1 --cols 8 --out 5.results/ki67_comparison_plot_bcdata.pdf\n\n"
            "SHIDC-B-Ki-67:\n"
            "python 4.utils/plot_multiple_models.py "
            "5.results/gpt5.2/shid_bare/ki67_results.csv "
            "5.results/gemini3-pro/shid/ki67_results.csv "
            "5.results/grok-4-0709/shid/ki67_results.csv "
            "5.results/haiku4-5/shid/ki67_results.csv "
            "5.results/Qwen3-VL-32B/shid/ki67_results.csv "
            "5.results/gemma3_27b/shid/ki67_results.csv "
            "5.results/qwen2.5vl_32b/shid/ki67_results.csv "
            "5.results/llava-llama3_8b/shid/ki67_results.csv "
            "--rows 1 --cols 8 --out 5.results/ki67_comparison_plot_shid.pdf"
            "\n\nNo CSV paths supplied — using the default list.\n"
        )

    plot_models(csv_list, args.rows, args.cols, Path(args.out))
