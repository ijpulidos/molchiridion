"""
Compare dg.csv/ddg.csv outputs from two analyze_results.py runs — typically
NEQ Switching vs. NEQ Cycling on the same ligand network — and report how well
the two protocols agree.

Each input CSV is exactly what analyze_results.py writes:
  dg.csv:  label, DG (kcal/mol), uncertainty (kcal/mol), source, computational
  ddg.csv: labelA, labelB, DDG (kcal/mol), uncertainty (kcal/mol), source, computational

Only the computational rows (MLE absolute values for dg.csv, direct-edge
values for ddg.csv) are compared. An edge stored as A->B by one method and
B->A by the other is matched with its sign flipped.

Consistency check (optional, recommended)
-----------------------------------------
With --run-dirs-a / --run-dirs-b (the run directories that went into each
analyze_results.py call), the run_info.json files are checked before
comparing numbers:
  - both methods ran the same set of edges (matched on mapping_key, the
    protocol-independent identity of the ligands + atom mapping);
  - paired edges have the same ligand orientation;
  - paired edges used identical shared settings (force field, temperature,
    solvation, ...; see neq_shared_settings.py). A mismatch is an error unless
    --allow-settings-mismatch is given. gpu_device_index is ignored.

Output
------
Prints MUE, RMSE, and Pearson R between the two methods for both DG and DDG.
Writes two scatter plots (--output-dir, default: .):
  dg_comparison.png    method A vs method B absolute DG
  ddg_comparison.png   method A vs method B relative DDG

Usage
-----
    python compare_results.py \\
        --dg-a plots_switching/dg.csv --ddg-a plots_switching/ddg.csv \\
        --dg-b plots_cycling/dg.csv --ddg-b plots_cycling/ddg.csv \\
        --name-a "NEQ Switching" --name-b "NEQ Cycling" \\
        --run-dirs-a results_switching/edge_* --run-dirs-b results_cycling/edge_* \\
        --output-dir compare/
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _load_computational_dg(path):
    df = pd.read_csv(path)
    computed = df[df["computational"]][["label", "DG (kcal/mol)"]]
    if computed["label"].duplicated().any():
        dupes = computed.loc[computed["label"].duplicated(), "label"].tolist()
        raise ValueError(f"{path}: multiple computational DG sources for label(s) {dupes}; expected one (MLE)")
    return computed.set_index("label")


def _load_computational_ddg(path):
    df = pd.read_csv(path)
    computed = df[df["computational"]][["labelA", "labelB", "DDG (kcal/mol)"]]
    key = list(zip(computed["labelA"], computed["labelB"]))
    if len(key) != len(set(key)):
        raise ValueError(f"{path}: multiple computational DDG rows for the same edge; expected one per edge")
    return computed.set_index(["labelA", "labelB"])


def _stats(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    diff = b - a
    mue = np.mean(np.abs(diff))
    rmse = np.sqrt(np.mean(diff**2))
    r = np.corrcoef(a, b)[0, 1] if len(a) > 1 else float("nan")
    return mue, rmse, r


def compare_dg(path_a, path_b, name_a, name_b, output_dir):
    computed_a = _load_computational_dg(path_a)
    computed_b = _load_computational_dg(path_b)

    merged = computed_a.join(computed_b, how="inner", lsuffix=f"_{name_a}", rsuffix=f"_{name_b}")
    if merged.empty:
        raise ValueError("No overlapping ligands between the two dg.csv files")

    missing = set(computed_a.index) ^ set(computed_b.index)
    if missing:
        print(f"  Warning: ligands present in only one dg.csv, excluded from comparison: {sorted(missing)}")

    dg_a_col, dg_b_col = f"DG (kcal/mol)_{name_a}", f"DG (kcal/mol)_{name_b}"
    mue, rmse, r = _stats(merged[dg_a_col], merged[dg_b_col])
    print(f"  DG:  n={len(merged)}  MUE={mue:.3f} kcal/mol  RMSE={rmse:.3f} kcal/mol  R={r:.3f}")

    _scatter(
        merged[dg_a_col], merged[dg_b_col],
        labels=merged.index,
        xlabel=f"DG {name_a} (kcal/mol)", ylabel=f"DG {name_b} (kcal/mol)",
        title=f"Absolute DG: {name_a} vs {name_b}\nMUE={mue:.2f}, RMSE={rmse:.2f}, R={r:.3f}",
        out_path=output_dir / "dg_comparison.png",
    )


def _align_reversed_edges(reference, other):
    """
    Return *other* with any edge stored as (B, A) — while *reference* has (A, B) —
    re-indexed as (A, B) with its DDG sign flipped, so the two can be joined.
    """
    ref_edges = set(reference.index)
    rows = {}
    for (a, b), row in other.iterrows():
        if (a, b) not in ref_edges and (b, a) in ref_edges:
            rows[(b, a)] = -row["DDG (kcal/mol)"]
        else:
            rows[(a, b)] = row["DDG (kcal/mol)"]
    aligned = pd.DataFrame({"DDG (kcal/mol)": pd.Series(rows)})
    aligned.index.names = ["labelA", "labelB"]
    n_flipped = sum(1 for e in other.index if e not in ref_edges and e[::-1] in ref_edges)
    return aligned, n_flipped


def compare_ddg(path_a, path_b, name_a, name_b, output_dir):
    computed_a = _load_computational_ddg(path_a)
    computed_b, n_flipped = _align_reversed_edges(computed_a, _load_computational_ddg(path_b))
    if n_flipped:
        print(f"  Note: {n_flipped} edge(s) in {path_b} are stored in the opposite direction; matched with sign flipped")

    merged = computed_a.join(computed_b, how="inner", lsuffix=f"_{name_a}", rsuffix=f"_{name_b}")
    if merged.empty:
        raise ValueError("No overlapping edges between the two ddg.csv files")

    missing = set(computed_a.index) ^ set(computed_b.index)
    if missing:
        print(f"  Warning: edges present in only one ddg.csv, excluded from comparison: {sorted(missing)}")

    ddg_a_col, ddg_b_col = f"DDG (kcal/mol)_{name_a}", f"DDG (kcal/mol)_{name_b}"
    mue, rmse, r = _stats(merged[ddg_a_col], merged[ddg_b_col])
    print(f"  DDG: n={len(merged)}  MUE={mue:.3f} kcal/mol  RMSE={rmse:.3f} kcal/mol  R={r:.3f}")

    edge_labels = [f"{a} -> {b}" for a, b in merged.index]
    _scatter(
        merged[ddg_a_col], merged[ddg_b_col],
        labels=edge_labels,
        xlabel=f"DDG {name_a} (kcal/mol)", ylabel=f"DDG {name_b} (kcal/mol)",
        title=f"Relative DDG: {name_a} vs {name_b}\nMUE={mue:.2f}, RMSE={rmse:.2f}, R={r:.3f}",
        out_path=output_dir / "ddg_comparison.png",
    )


_IGNORED_SETTINGS = {("engine_settings", "gpu_device_index")}


def _load_run_infos(run_dirs, name):
    """Map mapping_key -> (run_dir, run_info) for one method; old runs without mapping_key are reported."""
    by_key, without_key = {}, []
    for run_dir in run_dirs:
        path = Path(run_dir) / "run_info.json"
        with open(path) as fh:
            info = json.load(fh)
        key = info.get("mapping_key")
        if key is None:
            without_key.append(str(run_dir))
            continue
        if key in by_key:
            # Replicates of the same edge are fine (analyze_results.py averages them),
            # but they must agree among themselves too.
            by_key[key].append((run_dir, info))
        else:
            by_key[key] = [(run_dir, info)]
    if without_key:
        print(
            f"  Warning: {len(without_key)} {name} run(s) have no mapping_key in run_info.json "
            f"(written by an older run script); they are not checked: {without_key}"
        )
    return by_key


def _settings_differences(settings_a, settings_b):
    """List 'section.field: a != b' strings for every differing shared setting."""
    diffs = []
    for section in sorted(set(settings_a) | set(settings_b)):
        va, vb = settings_a.get(section), settings_b.get(section)
        if isinstance(va, dict) or isinstance(vb, dict):
            va, vb = va or {}, vb or {}
            for field in sorted(set(va) | set(vb)):
                if (section, field) in _IGNORED_SETTINGS:
                    continue
                if va.get(field) != vb.get(field):
                    diffs.append(f"{section}.{field}: {va.get(field)!r} != {vb.get(field)!r}")
        elif va != vb:
            diffs.append(f"{section}: {va!r} != {vb!r}")
    return diffs


def check_run_consistency(run_dirs_a, run_dirs_b, name_a, name_b):
    """
    Check that both methods ran the same edges, in the same orientation, with the
    same shared settings. Returns the number of settings mismatches found.
    """
    runs_a = _load_run_infos(run_dirs_a, name_a)
    runs_b = _load_run_infos(run_dirs_b, name_b)

    def describe(entries):
        info = entries[0][1]
        return f"{info['ligand_a']} -> {info['ligand_b']}"

    only_a = sorted(set(runs_a) - set(runs_b))
    only_b = sorted(set(runs_b) - set(runs_a))
    for key in only_a:
        print(f"  Warning: edge {describe(runs_a[key])} ran only with {name_a}")
    for key in only_b:
        print(f"  Warning: edge {describe(runs_b[key])} ran only with {name_b}")

    n_mismatch = 0
    paired = sorted(set(runs_a) & set(runs_b))
    for key in paired:
        entries = runs_a[key] + runs_b[key]
        ref_dir, ref = entries[0]
        for run_dir, info in entries[1:]:
            if (info["ligand_a"], info["ligand_b"]) != (ref["ligand_a"], ref["ligand_b"]):
                # Same mapping_key implies the same mapping, so this should never happen.
                print(f"  Error: {run_dir} and {ref_dir} share a mapping_key but differ in ligand orientation")
                n_mismatch += 1
            if "shared_settings" not in info or "shared_settings" not in ref:
                print(f"  Warning: no shared_settings recorded in {run_dir} or {ref_dir}; settings not checked")
                continue
            diffs = _settings_differences(ref["shared_settings"], info["shared_settings"])
            if diffs:
                n_mismatch += 1
                print(f"  Settings mismatch for edge {describe(entries)} ({ref_dir} vs {run_dir}):")
                for d in diffs:
                    print(f"    {d}")

    print(
        f"  Checked {len(paired)} paired edge(s); {len(only_a)} only in {name_a}, "
        f"{len(only_b)} only in {name_b}; {n_mismatch} mismatch(es)."
    )
    return n_mismatch


def _scatter(x, y, labels, xlabel, ylabel, title, out_path):
    import matplotlib.pyplot as plt

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(x, y, color="tab:blue", zorder=3)
    for xi, yi, label in zip(x, y, labels):
        ax.annotate(str(label), (xi, yi), fontsize=7, xytext=(3, 3), textcoords="offset points")

    lo = min(x.min(), y.min()) - 0.5
    hi = max(x.max(), y.max()) + 0.5
    ax.plot([lo, hi], [lo, hi], color="grey", linestyle="--", linewidth=1, zorder=1, label="y = x")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dg-a", required=True, metavar="CSV", help="dg.csv from the first method")
    parser.add_argument("--ddg-a", required=True, metavar="CSV", help="ddg.csv from the first method")
    parser.add_argument("--dg-b", required=True, metavar="CSV", help="dg.csv from the second method")
    parser.add_argument("--ddg-b", required=True, metavar="CSV", help="ddg.csv from the second method")
    parser.add_argument("--name-a", default="switching", help="Label for the first method (default: switching)")
    parser.add_argument("--name-b", default="cycling", help="Label for the second method (default: cycling)")
    parser.add_argument("--output-dir", default=".", metavar="DIR", help="Directory for output plots (default: .)")
    parser.add_argument("--run-dirs-a", nargs="+", metavar="DIR", help="Run directories behind the first method's CSVs; enables the consistency check")
    parser.add_argument("--run-dirs-b", nargs="+", metavar="DIR", help="Run directories behind the second method's CSVs; enables the consistency check")
    parser.add_argument("--allow-settings-mismatch", action="store_true", help="Report shared-settings mismatches between methods as warnings instead of failing")
    args = parser.parse_args()

    if bool(args.run_dirs_a) != bool(args.run_dirs_b):
        parser.error("--run-dirs-a and --run-dirs-b must be given together")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.run_dirs_a:
        print(f"Checking run consistency ({args.name_a} vs {args.name_b}) ...")
        n_mismatch = check_run_consistency(args.run_dirs_a, args.run_dirs_b, args.name_a, args.name_b)
        if n_mismatch and not args.allow_settings_mismatch:
            raise SystemExit(
                f"{n_mismatch} mismatch(es) between the two methods' runs: they are not a like-for-like "
                "comparison. Fix the runs, or pass --allow-settings-mismatch to compare anyway."
            )

    print(f"Comparing DG ({args.name_a} vs {args.name_b}) ...")
    compare_dg(args.dg_a, args.dg_b, args.name_a, args.name_b, output_dir)

    print(f"Comparing DDG ({args.name_a} vs {args.name_b}) ...")
    compare_ddg(args.ddg_a, args.ddg_b, args.name_a, args.name_b, output_dir)


if __name__ == "__main__":
    main()
