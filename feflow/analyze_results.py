"""
Analyze NonEquilibriumSwitching or NonEquilibriumCycling results and produce cinnabar plots
and CSV data files.

Each run directory must contain:
  protocol_result.json  — written by run_nonequilibrium_switching.py or run_nonequilibrium_cycling.py
  run_info.json         — written by the run script (ligand_a, ligand_b)

An optional experimental CSV provides absolute binding free energies for comparison:
  columns: ligand,DG,uncertainty  (values in kcal/mol)

Replicas
--------
Run directories for the same edge (same ligand pair, either direction) are treated as
independent replicas, one sample per directory (e.g. results/edge_3/rep_0, rep_1, ...).
Per edge:
  DDG         = mean of the replica DDGs (complex - solvent per replica)
  uncertainty = SEM across replicas, std(ddof=1)/sqrt(n)
The per-run BAR bootstrap error is not used for the estimate, since it ignores correlation
between snapshots, except as a fallback: n=1 uses it directly, and n=2 uses
max(SEM, rms_bootstrap/sqrt(n)) because a 2-point SEM is very noisy.
The per-edge mean +/- uncertainty is what goes into cinnabar's MLE and the plots.

Output files
------------
Always written:
  network.png     — perturbation network topology
  ddg.csv         — per-edge DDG values (computed and, if provided, experimental)
  dg.csv          — per-ligand absolute DG values (MLE computed and, if provided, experimental);
                    with --experimental, "DG shifted (kcal/mol)" puts MLE values on the
                    experimental scale (as plotted in dg.png)
  edge_stats.csv  — per-edge replica statistics: n, mean, uncertainty used, replica sd/SEM,
                    rms bootstrap error and sd/bootstrap ratio (>1: bootstrap underestimates)
  replicas.csv    — one row per run dir: replica id, DDG, bootstrap error

With --experimental:
  all_ddg.png   — all-pairwise computed vs experimental DDG scatter
  ddg.png       — direct-edge computed vs experimental DDG scatter
  dg.png        — MLE absolute FE vs experimental scatter

Usage
-----
    # Relative FE network from computed results only
    python analyze_results.py results/run_0/ results/run_1/ ...

    # With experimental absolute FEs for comparison
    python analyze_results.py results/run_*/ --experimental exp_dg.csv \\
        --method-name "NEQ Switching" --target-name "TYK2" --output-dir plots/

    # Cycling results
    python analyze_results.py results_cycling/edge_*/ --experimental exp_dg.csv \\
        --method-name "NEQ Cycling" --target-name "TYK2" --output-dir plots_cycling/
"""

import argparse
import json
from pathlib import Path


def _load_single_result(run_dir):
    """Load a run directory, returning (info, result_or_phase_pair).

    For two-phase runs (complex + solvent subdirs present) returns a tuple of
    (result_complex, result_solvent).  For legacy single-phase runs returns the
    single ProtocolResult directly.
    """
    run_dir = Path(run_dir)
    info_path = run_dir / "run_info.json"

    if not info_path.exists():
        raise FileNotFoundError(f"Missing run_info.json in {run_dir}")

    with open(info_path) as fh:
        info = json.load(fh)

    from gufe.protocols import ProtocolResult

    complex_path = run_dir / "complex" / "protocol_result.json"
    solvent_path = run_dir / "solvent" / "protocol_result.json"
    legacy_path = run_dir / "protocol_result.json"

    if complex_path.exists() and solvent_path.exists():
        result_complex = ProtocolResult.from_json(complex_path)
        result_solvent = ProtocolResult.from_json(solvent_path)
        return info, (result_complex, result_solvent)

    if legacy_path.exists():
        return info, ProtocolResult.from_json(legacy_path)

    raise FileNotFoundError(
        f"No protocol_result.json found in {run_dir} (checked complex/, solvent/, and root)"
    )


def _build_femap(run_dirs, n_bootstraps):
    import numpy as np
    from cinnabar import FEMap, Measurement

    # First pass: collect all (ddg, unc) values per (ligand_a, ligand_b) pair
    raw = {}
    units = None
    failed = []

    for run_dir in run_dirs:
        print(f"  loading {run_dir} ...")
        try:
            info, result = _load_single_result(run_dir)

            if isinstance(result, tuple):
                # Two-phase: ΔΔG_binding = ΔG_complex - ΔG_solvent
                result_complex, result_solvent = result
                ddg_complex = result_complex.get_estimate().to("kcal/mol")
                ddg_solvent = result_solvent.get_estimate().to("kcal/mol")
                ddg = ddg_complex - ddg_solvent

                unc_complex = result_complex.get_uncertainty(n_bootstraps=n_bootstraps).to("kcal/mol")
                unc_solvent = result_solvent.get_uncertainty(n_bootstraps=n_bootstraps).to("kcal/mol")
                unc = (
                    np.sqrt(unc_complex.magnitude**2 + unc_solvent.magnitude**2)
                    * unc_complex.units
                )
            else:
                ddg = result.get_estimate().to("kcal/mol")
                unc = result.get_uncertainty(n_bootstraps=n_bootstraps).to("kcal/mol")
        except Exception as e:
            print(f"  SKIPPING {run_dir}: {type(e).__name__}: {e}")
            failed.append((run_dir, f"{type(e).__name__}: {e}"))
            continue

        if units is None:
            units = ddg.units

        # Group replicas by ligand pair regardless of direction; the first-seen
        # orientation defines the edge and reversed runs get their sign flipped.
        a, b = info["ligand_a"], info["ligand_b"]
        pair = frozenset((a, b))
        edge = raw.setdefault(pair, {"labels": (a, b), "samples": [], "mapping_keys": set()})
        sign = 1.0 if edge["labels"] == (a, b) else -1.0
        edge["samples"].append({
            "run_dir": str(run_dir),
            "replica": info.get("replica"),
            "ddg": sign * ddg.magnitude,
            "boot_unc": unc.magnitude,
        })
        if "mapping_key" in info:
            edge["mapping_keys"].add(info["mapping_key"])

    if failed:
        print(f"\nWARNING: {len(failed)} of {len(run_dirs)} run(s) skipped (incomplete or failed):")
        for run_dir, reason in failed:
            print(f"  {run_dir}: {reason}")
        print()
    if not raw:
        raise SystemExit("No usable results found; nothing to analyze.")

    # Second pass: per-edge statistics across independent replicas.
    #   estimate    = mean of replica DDGs
    #   uncertainty = SEM across replicas = std(ddof=1) / sqrt(n)
    # The per-run BAR bootstrap error ignores correlation between snapshots, so it
    # is only used where the replica spread is unusable or unreliable:
    #   n == 1 -> bootstrap error of the single run
    #   n == 2 -> max(SEM, rms bootstrap error / sqrt(n))  (SEM from 2 points is very noisy)
    femap = FEMap()
    edge_rows, replica_rows = [], []
    for edge in raw.values():
        label_a, label_b = edge["labels"]
        samples = edge["samples"]
        ddg_vals = np.array([s["ddg"] for s in samples])
        boot_vals = np.array([s["boot_unc"] for s in samples])
        n = len(samples)

        mean = ddg_vals.mean()
        boot_rms = np.sqrt(np.mean(boot_vals**2))
        sd = ddg_vals.std(ddof=1) if n > 1 else np.nan
        sem = sd / np.sqrt(n) if n > 1 else np.nan

        if n == 1:
            unc, unc_source = boot_rms, "bootstrap (n=1)"
        elif n == 2:
            boot_of_mean = boot_rms / np.sqrt(n)
            unc, unc_source = (sem, "SEM") if sem >= boot_of_mean else (boot_of_mean, "bootstrap floor (n=2)")
        else:
            unc, unc_source = sem, "SEM"

        replica_ids = [s["replica"] for s in samples if s["replica"] is not None]
        if len(replica_ids) != len(set(replica_ids)):
            print(f"  WARNING: {label_a} -> {label_b}: repeated replica ids {sorted(replica_ids)} "
                  "(still counted as separate samples, one per run dir)")
        if len(edge["mapping_keys"]) > 1:
            print(f"  WARNING: {label_a} -> {label_b}: replicas come from {len(edge['mapping_keys'])} "
                  "different atom mappings; they are pooled anyway")

        print(
            f"  {label_a} -> {label_b}: n={n}  DDG = {mean:.3f} +/- {unc:.3f} kcal/mol [{unc_source}]"
            + (f"  (replica sd {sd:.3f}, rms bootstrap {boot_rms:.3f}, ratio {sd / boot_rms:.2f})" if n > 1 else "")
        )

        edge_rows.append({
            "ligand_a": label_a,
            "ligand_b": label_b,
            "n_replicas": n,
            "ddg_mean": mean,
            "uncertainty": unc,
            "uncertainty_source": unc_source,
            "replica_sd": sd,
            "replica_sem": sem,
            "bootstrap_rms": boot_rms,
            # >1 means the per-run bootstrap errors underestimate the real run-to-run spread
            "sd_over_bootstrap": sd / boot_rms if n > 1 and boot_rms > 0 else np.nan,
        })
        for s in samples:
            replica_rows.append({"ligand_a": label_a, "ligand_b": label_b, **s})

        femap.add_measurement(Measurement(
            labelA=label_a,
            labelB=label_b,
            DG=mean * units,
            uncertainty=unc * units,
            computational=True,
        ))

    n_counts = sorted({r["n_replicas"] for r in edge_rows})
    print(f"\n  {len(edge_rows)} edge(s); replicas per edge: {n_counts}")
    ratios = [r["sd_over_bootstrap"] for r in edge_rows if not np.isnan(r["sd_over_bootstrap"])]
    if ratios:
        print(f"  median replica-sd / bootstrap ratio: {np.median(ratios):.2f} "
              "(>1: per-run bootstrap errors are too small)")

    return femap, edge_rows, replica_rows


def _load_experimental(exp_csv):
    import csv
    from cinnabar import Measurement, ReferenceState
    from openff.units import unit

    measurements = []
    with open(exp_csv) as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            m = Measurement(
                labelA=ReferenceState(),
                labelB=row["ligand"],
                DG=float(row["DG"]) * unit.kilocalorie_per_mole,
                uncertainty=float(row["uncertainty"]) * unit.kilocalorie_per_mole,
                computational=False,
                source="experiment",
            )
            measurements.append(m)
    return measurements


def _experimental_centring(femap):
    """Means used to put MLE DGs on the experimental scale, as cinnabar's plot_DGs does.

    Both means are over the ligands with an MLE value and an experimental value.
    Returns (exp_mean, comp_mean, n_common), or None without experimental data.
    """
    df = femap.get_absolute_dataframe()
    comp = df[df["computational"] & (df["source"] == "MLE")].set_index("label")["DG (kcal/mol)"]
    exp = df[~df["computational"]].set_index("label")["DG (kcal/mol)"]
    common = comp.index.intersection(exp.index)
    if common.empty:
        return None
    return exp[common].mean(), comp[common].mean(), len(common)


def _write_csvs(femap, output_dir, centring=None):
    """Write DDG and DG data from the FEMap to CSV files.

    ddg.csv contains per-edge relative FEs (all sources: computed and experimental).
    dg.csv contains per-ligand absolute FEs (MLE computed and experimental). With
    experimental data it also has "DG shifted (kcal/mol)": the MLE values shifted so
    their mean over the ligands with experimental data equals the experimental mean,
    i.e. the values plotted in dg.png (empty for experimental rows).
    """
    ddg_path = output_dir / "ddg.csv"
    femap.get_relative_dataframe().to_csv(ddg_path, index=False)
    print(f"Saved: {ddg_path}")

    dg_path = output_dir / "dg.csv"
    dg_df = femap.get_absolute_dataframe()
    if centring is not None:
        exp_mean, comp_mean, _ = centring
        mle = dg_df["computational"] & (dg_df["source"] == "MLE")
        dg_df.loc[mle, "DG shifted (kcal/mol)"] = dg_df.loc[mle, "DG (kcal/mol)"] - comp_mean + exp_mean
    dg_df.to_csv(dg_path, index=False)
    print(f"Saved: {dg_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "run_dirs",
        nargs="+",
        metavar="RUN_DIR",
        help="Run output directories (each must contain protocol_result.json and run_info.json)",
    )
    parser.add_argument(
        "--experimental",
        metavar="CSV",
        help="CSV with experimental absolute binding FEs (columns: ligand,DG,uncertainty in kcal/mol)",
    )
    parser.add_argument("--output-dir", default=".", metavar="DIR", help="Directory for output plots (default: .)")
    parser.add_argument("--method-name", default="NEQ Switching", help="Method name for plot labels")
    parser.add_argument("--target-name", default="", help="Target name for plot labels")
    parser.add_argument(
        "--n-bootstraps",
        type=int,
        default=1000,
        help="Bootstrap samples for uncertainty estimation (default: 1000)",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {len(args.run_dirs)} result(s) ...")
    femap, edge_rows, replica_rows = _build_femap(args.run_dirs, n_bootstraps=args.n_bootstraps)

    import pandas as pd
    for name, rows in (("edge_stats.csv", edge_rows), ("replicas.csv", replica_rows)):
        path = output_dir / name
        pd.DataFrame(rows).to_csv(path, index=False)
        print(f"Saved: {path}")

    has_experimental = bool(args.experimental)
    if has_experimental:
        print(f"Loading experimental data from {args.experimental} ...")
        for m in _load_experimental(args.experimental):
            femap.add_measurement(m)

    femap.generate_absolute_values()

    centring = _experimental_centring(femap) if has_experimental else None
    if centring is not None:
        print(f"Experimental mean over {centring[2]} ligands with both values: {centring[0]:.3f} kcal/mol")
    _write_csvs(femap, output_dir, centring)

    # Always: draw the perturbation network topology
    network_path = str(output_dir / "network.png")
    femap.draw_graph(title=f"{args.target_name} ({args.method_name})", filename=network_path)
    print(f"Saved: {network_path}")

    if has_experimental:
        from cinnabar.plotting import plot_DDGs, plot_DGs, plot_all_DDGs

        # All pairwise computed vs experimental DDGs scatter (uses MLE absolute values)
        all_ddg_path = str(output_dir / "all_ddg.png")
        plot_all_DDGs(
            femap,
            "MLE",
            method_name=args.method_name,
            target_name=args.target_name,
            filename=all_ddg_path,
        )
        print(f"Saved: {all_ddg_path}")

        # Computed vs experimental relative DDGs
        ddg_path = str(output_dir / "ddg.png")
        plot_DDGs(
            femap,
            "",
            method_name=args.method_name,
            target_name=args.target_name,
            filename=ddg_path,
        )
        print(f"Saved: {ddg_path}")

        # Absolute FEs: MLE-computed vs experimental, centred on the experimental mean
        exp_mean = centring[0] if centring is not None else 0.0
        dg_path = str(output_dir / "dg.png")
        plot_DGs(
            femap,
            "MLE",
            method_name=args.method_name,
            target_name=args.target_name,
            filename=dg_path,
            shift=exp_mean,
        )
        print(f"Saved: {dg_path}")
    else:
        print("No --experimental data provided; skipping DDG/DG scatter plots.")
        print("Supply a CSV (columns: ligand,DG,uncertainty in kcal/mol) to enable comparison plots.")


if __name__ == "__main__":
    main()
