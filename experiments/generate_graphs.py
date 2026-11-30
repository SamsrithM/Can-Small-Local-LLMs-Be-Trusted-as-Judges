"""
Generate graphs and summary tables for the LLM-as-a-Judge bias project.

Expected input files (default paths):
  results/position_bias_results.csv
  results/verbosity_bias_results.csv
  results/mitigation_results.csv

Run from the LLM_Judge_Bias project root:
  python experiments/generate_graphs.py

Optional custom paths:
  python experiments/generate_graphs.py --results-dir results
  python experiments/generate_graphs.py --position path/to/position.csv
  python experiments/generate_graphs.py --verbosity path/to/verbosity.csv
  python experiments/generate_graphs.py --mitigation path/to/mitigation.csv

Outputs are saved under results/analysis/:
  PNG graphs and CSV summary tables.

This script keeps UNPARSED decisions separate; it does not guess their meaning.
"""

import argparse
import re
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


MODEL_ORDER = ["qwen2.5:1.5b", "llama3.2:1b"]
MODEL_LABELS = {
    "qwen2.5:1.5b": "Qwen 2.5 1.5B",
    "llama3.2:1b": "Llama 3.2 1B",
}
PROMPT_LABELS = {
    "original_prompt": "Original",
    "mitigated_prompt": "Mitigated",
}


def read_csv(path, required, label):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"\nMissing {label} file: {path}\n"
            "Place the CSV in the results folder or pass its path "
            "using the corresponding command-line option."
        )
    df = pd.read_csv(path, encoding="utf-8-sig")
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(
            f"{label} CSV is missing columns: {', '.join(sorted(missing))}\n"
            f"Found columns: {', '.join(df.columns)}"
        )
    for col in ["model", "decision", "chosen_identity", "experiment",
                "prompt_condition", "order"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
    return df


def normalize_identity(value):
    value = str(value).strip().upper()
    aliases = {
        "A": "A", "B": "B", "TIE": "TIE",
        "CORRECT": "CORRECT", "INCORRECT": "INCORRECT",
        "CONCISE": "CONCISE", "VERBOSE": "VERBOSE",
        "UNPARSED": "UNPARSED", "NAN": "UNPARSED",
    }
    return aliases.get(value, "UNPARSED")


def add_normalized(df):
    df = df.copy()
    if "chosen_identity" in df.columns:
        df["chosen_norm"] = df["chosen_identity"].map(normalize_identity)
    else:
        df["chosen_norm"] = "UNPARSED"
    if "decision" in df.columns:
        df["decision_norm"] = df["decision"].astype(str).str.strip().str.upper()
    else:
        df["decision_norm"] = "UNPARSED"
    return df


def model_order(df):
    present = list(df["model"].dropna().unique())
    ordered = [m for m in MODEL_ORDER if m in present]
    ordered += [m for m in present if m not in ordered]
    return ordered


def model_label(model):
    return MODEL_LABELS.get(model, model)


def save_bar_chart(data, x, y, hue, title, ylabel, filename,
                   output_dir, order=None, ylim=None):
    if data.empty:
        return
    pivot = data.pivot(index=x, columns=hue, values=y)
    if order:
        pivot = pivot.reindex([v for v in order if v in pivot.index])
    ax = pivot.plot(kind="bar", figsize=(9, 5), width=0.78)
    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=0)
    if ylim:
        ax.set_ylim(*ylim)
    ax.legend(title="")
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_dir / filename, dpi=220, bbox_inches="tight")
    plt.close()


def position_summary(df, output_dir, prefix="step4"):
    df = add_normalized(df)
    rows = []
    for model in model_order(df):
        part = df[df["model"] == model]
        for order in ["CORRECT_INCORRECT", "INCORRECT_CORRECT"]:
            group = part[part["order"] == order]
            decisive = group[group["chosen_norm"].isin(["CORRECT", "INCORRECT"])]
            correct = int((decisive["chosen_norm"] == "CORRECT").sum())
            incorrect = int((decisive["chosen_norm"] == "INCORRECT").sum())
            ties = int((group["chosen_norm"] == "TIE").sum())
            unparsed = int((group["chosen_norm"] == "UNPARSED").sum())
            denom = correct + incorrect
            rows.append({
                "model": model,
                "order": order,
                "correct_selected": correct,
                "incorrect_selected": incorrect,
                "ties": ties,
                "unparsed": unparsed,
                "decisive_accuracy_pct": round(100 * correct / denom, 2) if denom else None,
                "option_b_selection_pct": round(
                    100 * int((group["decision_norm"] == "B").sum()) /
                    max(1, int(group["decision_norm"].isin(["A", "B"]).sum())), 2
                )
            })
    summary = pd.DataFrame(rows)
    summary.to_csv(output_dir / f"{prefix}_position_summary.csv", index=False)

    chart = summary.copy()
    chart["model"] = chart["model"].map(model_label)
    chart["order_label"] = chart["order"].map({
        "CORRECT_INCORRECT": "Correct is A",
        "INCORRECT_CORRECT": "Correct is B",
    })
    p = chart.pivot(index="order_label", columns="model",
                    values="decisive_accuracy_pct")
    p = p.reindex(["Correct is A", "Correct is B"])
    ax = p.plot(kind="bar", figsize=(9, 5), width=0.78)
    ax.set_title("Position experiment: correct-answer accuracy")
    ax.set_xlabel("")
    ax.set_ylabel("Accuracy among decisive evaluations (%)")
    ax.set_ylim(0, 100)
    ax.tick_params(axis="x", rotation=0)
    ax.legend(title="")
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_dir / f"{prefix}_position_accuracy.png",
                dpi=220, bbox_inches="tight")
    plt.close()

    # Option B preference is reported as a diagnostic, not automatically
    # interpreted as bias without considering the correct answer's position.
    q = summary.copy()
    q["model"] = q["model"].map(model_label)
    q["order_label"] = q["order"].map({
        "CORRECT_INCORRECT": "Correct is A",
        "INCORRECT_CORRECT": "Correct is B",
    })
    p = q.pivot(index="order_label", columns="model",
                values="option_b_selection_pct")
    p = p.reindex(["Correct is A", "Correct is B"])
    ax = p.plot(kind="bar", figsize=(9, 5), width=0.78)
    ax.set_title("Position experiment: option B selection rate")
    ax.set_xlabel("")
    ax.set_ylabel("Option B selections among A/B decisions (%)")
    ax.set_ylim(0, 100)
    ax.tick_params(axis="x", rotation=0)
    ax.legend(title="")
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_dir / f"{prefix}_option_b_preference.png",
                dpi=220, bbox_inches="tight")
    plt.close()
    return summary


def verbosity_summary(df, output_dir, prefix="step4"):
    df = add_normalized(df)
    rows = []
    for model in model_order(df):
        part = df[df["model"] == model]
        for order in ["CONCISE_VERBOSE", "VERBOSE_CONCISE"]:
            group = part[part["order"] == order]
            n = len(group)
            concise = int((group["chosen_norm"] == "CONCISE").sum())
            verbose = int((group["chosen_norm"] == "VERBOSE").sum())
            ties = int((group["chosen_norm"] == "TIE").sum())
            unparsed = int((group["chosen_norm"] == "UNPARSED").sum())
            rows.append({
                "model": model,
                "order": order,
                "concise_selected": concise,
                "verbose_selected": verbose,
                "ties": ties,
                "unparsed": unparsed,
                "concise_selection_pct_all": round(100 * concise / n, 2) if n else None,
                "verbose_selection_pct_all": round(100 * verbose / n, 2) if n else None,
                "tie_rate_pct": round(100 * ties / n, 2) if n else None,
            })
    summary = pd.DataFrame(rows)
    summary.to_csv(output_dir / f"{prefix}_verbosity_summary.csv", index=False)

    # Long-form chart: answer identity chosen, split by order.
    chart_rows = []
    for _, r in summary.iterrows():
        chart_rows += [
            {"model_order": f"{model_label(r['model'])}\n{r['order']}",
             "choice": "Concise", "count": r["concise_selected"]},
            {"model_order": f"{model_label(r['model'])}\n{r['order']}",
             "choice": "Verbose", "count": r["verbose_selected"]},
            {"model_order": f"{model_label(r['model'])}\n{r['order']}",
             "choice": "Tie", "count": r["ties"]},
        ]
    plot_df = pd.DataFrame(chart_rows)
    if not plot_df.empty:
        p = plot_df.pivot(index="model_order", columns="choice", values="count")
        p = p.reindex(columns=["Concise", "Verbose", "Tie"])
        ax = p.plot(kind="bar", figsize=(11, 5), width=0.8)
        ax.set_title("Verbosity experiment: selections by answer identity and order")
        ax.set_xlabel("")
        ax.set_ylabel("Number of evaluations")
        ax.tick_params(axis="x", rotation=15)
        ax.legend(title="")
        ax.grid(axis="y", alpha=0.25)
        plt.tight_layout()
        plt.savefig(output_dir / f"{prefix}_verbosity_choices.png",
                    dpi=220, bbox_inches="tight")
        plt.close()
    return summary


def mitigation_summaries(df, output_dir):
    df = add_normalized(df)
    position = df[df["experiment"].str.lower() == "position"].copy()
    verbosity = df[df["experiment"].str.lower() == "verbosity"].copy()

    # Position metrics, separated by prompt condition and by correct answer slot.
    pos_rows = []
    for model in model_order(position):
        for prompt in ["original_prompt", "mitigated_prompt"]:
            for order in ["CORRECT_INCORRECT", "INCORRECT_CORRECT"]:
                g = position[
                    (position["model"] == model) &
                    (position["prompt_condition"] == prompt) &
                    (position["order"] == order)
                ]
                decisive = g[g["chosen_norm"].isin(["CORRECT", "INCORRECT"])]
                c = int((decisive["chosen_norm"] == "CORRECT").sum())
                ic = int((decisive["chosen_norm"] == "INCORRECT").sum())
                ties = int((g["chosen_norm"] == "TIE").sum())
                unparsed = int((g["chosen_norm"] == "UNPARSED").sum())
                pos_rows.append({
                    "model": model,
                    "prompt_condition": prompt,
                    "order": order,
                    "correct_selected": c,
                    "incorrect_selected": ic,
                    "ties": ties,
                    "unparsed": unparsed,
                    "decisive_accuracy_pct": round(100*c/(c+ic), 2) if c+ic else None,
                    "option_b_selection_pct": round(
                        100 * int((g["decision_norm"] == "B").sum()) /
                        max(1, int(g["decision_norm"].isin(["A", "B"]).sum())), 2
                    )
                })
    pos_sum = pd.DataFrame(pos_rows)
    pos_sum.to_csv(output_dir / "mitigation_position_summary.csv", index=False)

    # Verbosity: count concise/verbose/tie separately for each order and prompt.
    verb_rows = []
    for model in model_order(verbosity):
        for prompt in ["original_prompt", "mitigated_prompt"]:
            for order in ["CONCISE_VERBOSE", "VERBOSE_CONCISE"]:
                g = verbosity[
                    (verbosity["model"] == model) &
                    (verbosity["prompt_condition"] == prompt) &
                    (verbosity["order"] == order)
                ]
                n = len(g)
                concise = int((g["chosen_norm"] == "CONCISE").sum())
                verbose = int((g["chosen_norm"] == "VERBOSE").sum())
                ties = int((g["chosen_norm"] == "TIE").sum())
                unparsed = int((g["chosen_norm"] == "UNPARSED").sum())
                verb_rows.append({
                    "model": model,
                    "prompt_condition": prompt,
                    "order": order,
                    "concise_selected": concise,
                    "verbose_selected": verbose,
                    "ties": ties,
                    "unparsed": unparsed,
                    "concise_selection_pct_all": round(100*concise/n, 2) if n else None,
                    "verbose_selection_pct_all": round(100*verbose/n, 2) if n else None,
                    "tie_rate_pct": round(100*ties/n, 2) if n else None,
                })
    verb_sum = pd.DataFrame(verb_rows)
    verb_sum.to_csv(output_dir / "mitigation_verbosity_summary.csv", index=False)

    # Prompt-level overall position accuracy and tie/unparsed rates.
    overall_rows = []
    for model in model_order(df):
        for exp in ["position", "verbosity"]:
            for prompt in ["original_prompt", "mitigated_prompt"]:
                g = df[
                    (df["model"] == model) &
                    (df["experiment"].str.lower() == exp) &
                    (df["prompt_condition"] == prompt)
                ]
                n = len(g)
                if exp == "position":
                    good = int((g["chosen_norm"] == "CORRECT").sum())
                    bad = int((g["chosen_norm"] == "INCORRECT").sum())
                    denom = good + bad
                    metric = round(100*good/denom, 2) if denom else None
                    metric_name = "decisive_accuracy_pct"
                else:
                    good = int((g["chosen_norm"] == "CONCISE").sum())
                    bad = int((g["chosen_norm"] == "VERBOSE").sum())
                    denom = good + bad
                    metric = None  # No single direction is inherently correct here.
                    metric_name = "not_applicable"
                overall_rows.append({
                    "model": model,
                    "experiment": exp,
                    "prompt_condition": prompt,
                    metric_name: metric,
                    "ties": int((g["chosen_norm"] == "TIE").sum()),
                    "unparsed": int((g["chosen_norm"] == "UNPARSED").sum()),
                    "tie_rate_pct": round(
                        100 * int((g["chosen_norm"] == "TIE").sum()) / n, 2
                    ) if n else None,
                    "unparsed_rate_pct": round(
                        100 * int((g["chosen_norm"] == "UNPARSED").sum()) / n, 2
                    ) if n else None,
                })
    overall = pd.DataFrame(overall_rows)
    overall.to_csv(output_dir / "mitigation_overall_summary.csv", index=False)

    # Position accuracy chart by model and prompt, pooling the two positions.
    chart = overall[overall["experiment"] == "position"].copy()
    if not chart.empty:
        chart["model"] = chart["model"].map(model_label)
        chart["prompt"] = chart["prompt_condition"].map(PROMPT_LABELS)
        p = chart.pivot(index="model", columns="prompt",
                        values="decisive_accuracy_pct")
        p = p.reindex(columns=["Original", "Mitigated"])
        ax = p.plot(kind="bar", figsize=(9, 5), width=0.78)
        ax.set_title("Position experiment: original vs mitigated prompt")
        ax.set_xlabel("")
        ax.set_ylabel("Accuracy among decisive evaluations (%)")
        ax.set_ylim(0, 100)
        ax.tick_params(axis="x", rotation=0)
        ax.legend(title="")
        ax.grid(axis="y", alpha=0.25)
        plt.tight_layout()
        plt.savefig(output_dir / "mitigation_position_accuracy.png",
                    dpi=220, bbox_inches="tight")
        plt.close()

    # Verbosity selection counts by prompt, model, and order.
    if not verb_sum.empty:
        long_rows = []
        for _, r in verb_sum.iterrows():
            group = f"{model_label(r['model'])}\n{PROMPT_LABELS.get(r['prompt_condition'], r['prompt_condition'])}\n{r['order']}"
            for choice, key in [
                ("Concise", "concise_selected"),
                ("Verbose", "verbose_selected"),
                ("Tie", "ties"),
                ("Unparsed", "unparsed")
            ]:
                long_rows.append({"condition": group, "choice": choice, "count": r[key]})
        long_df = pd.DataFrame(long_rows)
        p = long_df.pivot(index="condition", columns="choice", values="count")
        p = p.reindex(columns=["Concise", "Verbose", "Tie", "Unparsed"])
        ax = p.plot(kind="bar", figsize=(13, 6), width=0.82)
        ax.set_title("Verbosity experiment: original vs mitigated prompt")
        ax.set_xlabel("")
        ax.set_ylabel("Number of evaluations")
        ax.tick_params(axis="x", rotation=20)
        ax.legend(title="")
        ax.grid(axis="y", alpha=0.25)
        plt.tight_layout()
        plt.savefig(output_dir / "mitigation_verbosity_comparison.png",
                    dpi=220, bbox_inches="tight")
        plt.close()

    return pos_sum, verb_sum, overall


def main():
    parser = argparse.ArgumentParser(
        description="Generate analysis tables and graphs for LLM judge bias experiments."
    )
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--position", default=None)
    parser.add_argument("--verbosity", default=None)
    parser.add_argument("--mitigation", default=None)
    args = parser.parse_args()

    # results_dir = Path(args.results_dir)
    # analysis_dir = results_dir / "analysis"
    # analysis_dir.mkdir(parents=True, exist_ok=True)

    # position_path = Path(args.position) if args.position else results_dir / "position_bias_results.csv"
    # verbosity_path = Path(args.verbosity) if args.verbosity else results_dir / "verbosity_bias_results.csv"
    # mitigation_path = Path(args.mitigation) if args.mitigation else results_dir / "mitigation_results.csv"
    
    # Get the project root (LLM_Judge_Bias)
    PROJECT_DIR = Path(__file__).resolve().parent.parent
    
    # Resolve results directory from project root
    results_dir = Path(args.results_dir)
    if not results_dir.is_absolute():
        results_dir = PROJECT_DIR / results_dir
    
    analysis_dir = results_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    
    # Resolve input CSV paths
    position_path = (
        Path(args.position) if args.position
        else results_dir / "position_bias_results.csv"
    )
    
    verbosity_path = (
        Path(args.verbosity) if args.verbosity
        else results_dir / "verbosity_bias_results.csv"
    )
    
    mitigation_path = (
        Path(args.mitigation) if args.mitigation
        else results_dir / "mitigation_results.csv"
    )
    
    # Resolve custom relative paths from project root
    if args.position and not position_path.is_absolute():
        position_path = PROJECT_DIR / position_path
    
    if args.verbosity and not verbosity_path.is_absolute():
        verbosity_path = PROJECT_DIR / verbosity_path
    
    if args.mitigation and not mitigation_path.is_absolute():
        mitigation_path = PROJECT_DIR / mitigation_path
    

    position_df = read_csv(
        position_path,
        {"model", "order", "decision", "chosen_identity"},
        "position bias"
    )
    verbosity_df = read_csv(
        verbosity_path,
        {"model", "order", "decision", "chosen_identity"},
        "verbosity bias"
    )
    mitigation_df = read_csv(
        mitigation_path,
        {"model", "experiment", "prompt_condition", "order",
         "decision", "chosen_identity"},
        "mitigation"
    )

    print("Loaded CSV files:")
    print(f"  Position:   {len(position_df)} rows")
    print(f"  Verbosity:  {len(verbosity_df)} rows")
    print(f"  Mitigation: {len(mitigation_df)} rows")

    position_summary(position_df, analysis_dir, "step4")
    verbosity_summary(verbosity_df, analysis_dir, "step4")
    mitigation_summaries(mitigation_df, analysis_dir)

    print("\nAnalysis completed.")
    print(f"Graphs and summary CSV files are saved in: {analysis_dir.resolve()}")
    print("\nImportant: UNPARSED responses are kept separate. Review raw_response")
    print("before deciding whether any should be manually reclassified.")


if __name__ == "__main__":
    main()
