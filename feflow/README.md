# Nonequilibrium Free Energy Calculations

This directory contains scripts for running and analyzing nonequilibrium (NEQ) free energy calculations using [feflow](https://github.com/OpenFreeEnergy/feflow). Two protocols are supported:

| Protocol | Script | feflow class |
|---|---|---|
| NEQ Switching | `run_nonequilibrium_switching.py` | `NonEquilibriumSwitchingProtocol` |
| NEQ Cycling | `run_nonequilibrium_cycling.py` | `NonEquilibriumCyclingProtocol` |

**Switching** fires N independent one-way switches from pre-equilibrated endpoint snapshots.
**Cycling** runs N replicate full cycles — equilibrium at λ=0, switch to λ=1, equilibrium at λ=1, switch back — driven by a single `PeriodicNonequilibriumIntegrator` per replicate.

Both produce `protocol_result.json` files compatible with `analyze_results.py`.

**Switching workflow:**
```
run_nonequilibrium_switching.py  →  make_switching_trajectory.py  →  analyze_results.py
        (simulate)                        (visualize)                        (analyze)
```

**Cycling workflow:**
```
run_nonequilibrium_cycling.py  →  analyze_results.py
        (simulate)                        (analyze)
```

## Dependencies

- `feflow`, `openfe`, `gufe`, `kartograf`
- `openff-toolkit`, `openff-units`
- `openmm`, `MDAnalysis` (for trajectory writing in the switching visualizer)
- `cinnabar >= 0.5` (for analysis plots)
- `rdkit`

---

## 1. Running simulations — NEQ Switching

### Modes

The script supports three input modes. All simulation settings default to the protocol's built-in defaults unless explicitly overridden.

#### Quick test (no input files needed)

Runs benzene → toluene in vacuum using molecules bundled with `gufe`:

```bash
python run_nonequilibrium_switching.py
```

#### Single ligand pair

```bash
python run_nonequilibrium_switching.py \
    --ligand-a ligA.sdf \
    --ligand-b ligB.sdf \
    --output-dir results/ligA_ligB/
```

Add `--protein receptor.pdb` to include a protein; this also enables solvation automatically and triggers a **two-phase run** (see [Output files](#output-files-switching) below). Use `--solvate` without a protein for explicit solvent in the absence of a receptor (single-phase).

#### Multi-ligand network (recommended for production)

**Step 1 — plan the network** (generates atom mappings, partial charges, serializes the full network to JSON):

```bash
python run_nonequilibrium_switching.py \
    --molecules ligands.sdf \
    --protein receptor.pdb \
    --network-json network.json \
    --plan-only \
    --num-switches 50 \
    --neq-steps 5000
```

The JSON embeds all simulation settings so each run step inherits them automatically.

**Step 2 — run one transformation** (repeat for each edge in the network, typically in parallel):

```bash
python run_nonequilibrium_switching.py \
    --network-json network.json \
    --transformation-index 0 \
    --platform CUDA \
    --output-dir results/edge_0/
```

Settings are inherited from the network JSON. Any flag given on the command line overrides the embedded value.

### Simulation settings

| Flag | Default | Description |
|---|---|---|
| `--num-switches N` | 100 | Number of forward + reverse switch replicates |
| `--neq-steps N` | 2500 | Steps per nonequilibrium switch (10 ps at 4 fs timestep) |
| `--eq-steps N` | 1000 | Equilibration steps per endpoint before each switch |
| `--temperature T` | 300 | Temperature in Kelvin |
| `--platform P` | CPU | OpenMM platform: `CPU`, `CUDA`, `OpenCL`, `HIP` |
| `--charge-method M` | am1bcc | Partial charge method during planning: `am1bcc` or `nagl` |

When loading from `--network-json`, all of the above are inherited from the embedded protocol settings unless you explicitly pass the flag to override them.

### Output files (switching) {#output-files-switching}

**Two-phase run** (protein + solvent — computes binding ΔΔG):

```
neq_switching_run/
├── run_info.json               # ligand names and phases (used by analyze_results.py)
├── complex/
│   ├── protocol_result.json    # complex-leg ProtocolResult with all work values
│   ├── shared/
│   │   └── ...SetupUnit.../
│   │       ├── hybrid_topology_factory.pickle
│   │       ├── forward_initial_<uuid>.npy
│   │       ├── forward_final_<uuid>.npy
│   │       ├── reverse_initial_<uuid>.npy
│   │       └── reverse_final_<uuid>.npy
│   └── scratch/
└── solvent/
    ├── protocol_result.json    # solvent-leg ProtocolResult with all work values
    ├── shared/
    └── scratch/
```

**Single-phase run** (no protein — hydration free energy difference or vacuum):

```
neq_switching_run/
├── run_info.json
├── protocol_result.json
├── shared/
│   └── ...SetupUnit.../
│       ├── hybrid_topology_factory.pickle
│       ├── forward_initial_<uuid>.npy
│       ├── forward_final_<uuid>.npy
│       ├── reverse_initial_<uuid>.npy
│       └── reverse_final_<uuid>.npy
└── scratch/
```

---

## 2. Visualizing trajectories — `make_switching_trajectory.py`

> **Switching only.** This script reads the `forward_initial_*.npy` / `forward_final_*.npy` arrays written by the switching protocol. It is not compatible with cycling output.

Reconstructs the full alchemical hybrid trajectory from the saved position snapshots and writes PyMOL-ready PDB + DCD files.

```bash
python make_switching_trajectory.py results/edge_0/
```

Or point it at the `shared/` subdirectory directly:

```bash
python make_switching_trajectory.py results/edge_0/shared --out-dir viz/edge_0/
```

### How it works

During each NEQ switch, positions are saved in two arrays: `*_initial_*.npy` (old/stateA topology ordering) and `*_final_*.npy` (new/stateB topology ordering). This script maps both back onto the full hybrid topology using the `HybridTopologyFactory` pickle, so the trajectory shows all atoms — both the disappearing and appearing regions — simultaneously.

### Output

For each switch replicate, two files are written to `--out-dir` (default: `<run_dir>/visualization/`):

- `forward_<uuid>.pdb` — single-frame topology (first frame of the switch)
- `forward_<uuid>.dcd` — DCD trajectory of the full switch
- `reverse_<uuid>.pdb` / `reverse_<uuid>.dcd` — same for reverse switches

### Viewing in PyMOL

```
load forward_<uuid>.pdb, switch
load_traj forward_<uuid>.dcd, switch
```

The script prints these exact commands for each replicate when it finishes.

> **Note:** The run must have been executed with `keep_shared=True` (the default). If you manually set `keep_shared=False`, the `.npy` files and the `HybridTopologyFactory` pickle will not be on disk.

---

## 3. Running simulations — NEQ Cycling

### Modes

The input modes mirror the switching script exactly. All simulation settings default to the protocol's built-in defaults unless explicitly overridden.

#### Quick test (no input files needed)

```bash
python run_nonequilibrium_cycling.py
```

#### Single ligand pair

```bash
python run_nonequilibrium_cycling.py \
    --ligand-a ligA.sdf \
    --ligand-b ligB.sdf \
    --output-dir results/ligA_ligB/
```

As with switching, add `--protein receptor.pdb` for a two-phase RBFE run, or `--solvate` for explicit solvent without a receptor.

#### Multi-ligand network

**Step 1 — plan the network:**

```bash
python run_nonequilibrium_cycling.py \
    --molecules ligands.sdf \
    --protein receptor.pdb \
    --network-json network_cycling.json \
    --plan-only \
    --num-cycles 50 \
    --neq-steps 12500
```

**Step 2 — run one transformation:**

```bash
python run_nonequilibrium_cycling.py \
    --network-json network_cycling.json \
    --transformation-index 0 \
    --platform CUDA \
    --output-dir results/edge_0/
```

### Simulation settings

| Flag | Default | Description |
|---|---|---|
| `--num-cycles N` | 100 | Number of independent cycle replicates |
| `--neq-steps N` | 12500 | Steps per nonequilibrium half-cycle (50 ps at 4 fs timestep) |
| `--eq-steps N` | 12500 | Equilibration steps at each lambda endpoint per cycle |
| `--temperature T` | 300 | Temperature in Kelvin |
| `--platform P` | CPU | OpenMM platform: `CPU`, `CUDA`, `OpenCL`, `HIP` |
| `--traj-save-frequency N` | 2000 | Trajectory save frequency (in coarse steps); must be a multiple of `--work-save-frequency` |
| `--work-save-frequency N` | 500 | Work save frequency (in coarse steps); must divide `--traj-save-frequency` evenly |
| `--charge-method M` | am1bcc | Partial charge method during planning: `am1bcc` or `nagl` |

When loading from `--network-json`, all of the above are inherited from the embedded protocol settings unless you explicitly pass the flag to override them.

### Output files (cycling)

**Two-phase run** (protein + solvent — computes binding ΔΔG):

```
neq_cycling_run/
├── run_info.json               # ligand names and phases
├── complex/
│   ├── protocol_result.json    # complex-leg ProtocolResult with all work values
│   ├── shared/
│   │   ├── ...SetupUnit.../
│   │   │   ├── hybrid_topology_factory.pickle
│   │   │   ├── system.xml.bz2
│   │   │   ├── state.xml.bz2
│   │   │   ├── integrator.xml.bz2
│   │   │   └── minimized_hybrid_topology.pdb
│   │   └── ...CycleUnit_N.../  (one per replicate)
│   │       ├── forward_cycle_N.npy          # cumulative forward work
│   │       ├── reverse_cycle_N.npy          # cumulative reverse work
│   │       ├── forward_eq_old_cycle_N.npy   # trajectory snapshots
│   │       ├── forward_eq_new_cycle_N.npy
│   │       ├── forward_neq_old_cycle_N.npy
│   │       ├── forward_neq_new_cycle_N.npy
│   │       ├── reverse_eq_old_cycle_N.npy
│   │       ├── reverse_eq_new_cycle_N.npy
│   │       ├── reverse_neq_old_cycle_N.npy
│   │       └── reverse_neq_new_cycle_N.npy
│   └── scratch/
└── solvent/
    ├── protocol_result.json
    ├── shared/
    └── scratch/
```

**Single-phase run:**

```
neq_cycling_run/
├── run_info.json
├── protocol_result.json
├── shared/
│   ├── ...SetupUnit.../
│   └── ...CycleUnit_N.../
└── scratch/
```

---

## 4. Analyzing results — `analyze_results.py`

Works with output from **both** switching and cycling runs. gufe's type-aware JSON deserialization reconstructs the correct `ProtocolResult` subclass automatically, so the same script handles both without any flags.

```bash
python analyze_results.py results/edge_0/ results/edge_1/ results/edge_2/ \
    --method-name "NEQ Switching" \
    --target-name "TYK2" \
    --output-dir plots/
```

Each directory must contain `run_info.json`. The script automatically detects the run type from the directory layout:

- **Two-phase run** (`complex/protocol_result.json` + `solvent/protocol_result.json` present): computes ΔΔG_binding = ΔG_complex − ΔG_solvent, with the per-run bootstrap uncertainty propagated in quadrature.
- **Single-phase run** (`protocol_result.json` at the directory root): uses the result directly.

Directories that are missing files or whose results fail to load are skipped, and listed in a warning at the end of loading. The rest of the network is still analyzed.

### Replicas

Several run directories for the same edge (the same ligand pair, in either direction) are treated as independent replicas, one sample per directory. See [Running independent replicas](#running-independent-replicas). For each edge:

| | |
|---|---|
| Estimate | mean of the replica ΔΔGs |
| Uncertainty, n ≥ 3 | SEM across replicas, `std(ddof=1) / sqrt(n)` |
| Uncertainty, n = 2 | `max(SEM, rms_bootstrap / sqrt(2))`, since a 2-point SEM is very noisy |
| Uncertainty, n = 1 | the run's own BAR bootstrap error |

The per-run bootstrap error isn't used otherwise. It ignores correlation between the equilibrium snapshots the switches start from, so it tends to be too small. The per-edge mean ± uncertainty is what goes into cinnabar's MLE and the plots. `edge_stats.csv` reports `sd_over_bootstrap`, the replica standard deviation divided by the rms bootstrap error. Values well above 1 mean the per-run errors underestimate the real run-to-run spread.

### Options

| Flag | Default | Description |
|---|---|---|
| `--experimental CSV` | — | CSV with experimental absolute binding FEs for comparison |
| `--output-dir DIR` | `.` | Directory for output plots |
| `--method-name STR` | `NEQ Switching` | Method label on plots |
| `--target-name STR` | `` | Target label on plots |
| `--n-bootstraps N` | 1000 | Bootstrap samples for uncertainty estimation (reduce for speed) |

### Output plots

| File | Contents | Requires experimental data? |
|---|---|---|
| `all_ddg.png` | Computed pairwise DDGs across the full network | No |
| `ddg.png` | Computed vs experimental relative FEs (DDG scatter) | Yes |
| `dg.png` | Computed (MLE) vs experimental absolute FEs | Yes |

### Output data files

| File | Contents |
|---|---|
| `ddg.csv` | Per-edge relative FEs from the FEMap (computed and experimental) |
| `dg.csv` | Per-ligand absolute FEs (MLE computed and experimental). With `--experimental`, `DG shifted (kcal/mol)` holds the MLE values shifted so their mean over the ligands with experimental data equals the experimental mean, the same values plotted in `dg.png` |
| `edge_stats.csv` | Per edge: `n_replicas`, `ddg_mean`, `uncertainty` and `uncertainty_source`, `replica_sd`, `replica_sem`, `bootstrap_rms`, `sd_over_bootstrap` |
| `replicas.csv` | One row per run directory: `run_dir`, `replica`, `ddg`, `boot_unc` |

### Experimental data format

A CSV with one row per ligand and three columns (values in kcal/mol):

```csv
ligand,DG,uncertainty
ligand_A,-10.2,0.3
ligand_B,-9.7,0.4
ligand_C,-11.1,0.2
```

---

## Running the same network with both protocols

To compare cycling and switching on identical edges (same charged ligands, same atom mappings), give both scripts the same protocol-independent **GraphML ligand network** with `--ligand-network`, e.g. the `ligand_network.graphml` written by `release_benchmarks/tyk2/plan_rbfe_network.py`. Each script attaches its own protocol (defaults + CLI flags) and the protein from `--protein`.

Edges are ordered by atom-mapping key, so the order is the same in every process and for both protocols: index `i` is the same ligand pair for cycling and switching, and indexes `0..N-1` cover every edge exactly once. `--count-edges` prints `N`:

To make sure both protocols also use the same physics, pass both scripts the same **shared-settings file** with `--shared-settings`. It is a JSON file holding only the settings both protocols share: force field, thermodynamic state, solvation, partial charges, alchemical treatment, engine, lambda schedule, and the integrator fields `timestep`, `splitting`, `barostat`, `barostat_frequency` and `remove_com`. Quantities are strings with units, and field names and units are validated. Protocol-specific settings (step counts, `--num-cycles` / `--num-switches`, save frequencies) are rejected here and stay as each script's CLI flags. Precedence is: protocol defaults or the network JSON's embedded settings, then the shared file, then explicit CLI flags. `release_benchmarks/tyk2/shared_settings.json` matches the benchmark's choices (`openff-2.2.0`, CUDA, 300 K, 1 bar, 4 fs).

> `collision_rate` can't be matched through this file: NEQ cycling doesn't expose it and always uses the openmmtools default of 1/ps, which is also the switching default. Leave it at the default for both.

```bash
LN=release_benchmarks/tyk2/network_setup/ligand_network.graphml
PDB=release_benchmarks/tyk2/input_files/protein.pdb
SS=release_benchmarks/tyk2/shared_settings.json
N=$(python run_nonequilibrium_cycling.py --ligand-network $LN --protein $PDB --count-edges)
for i in $(seq 0 $((N-1))); do   # or a SLURM array over 0..N-1
    python run_nonequilibrium_cycling.py   --ligand-network $LN --protein $PDB --shared-settings $SS --transformation-index $i --output-dir results_cycling/edge_$i/
    python run_nonequilibrium_switching.py --ligand-network $LN --protein $PDB --shared-settings $SS --transformation-index $i --output-dir results_switching/edge_$i/
done
```

Each `run_info.json` records `protocol`, `edge_index`, `mapping_key` and `shared_settings` (the effective value of every shared setting). Pair cycling and switching results on `mapping_key`. For each pair, `shared_settings` should be identical. Networks loaded with `--network-json` are deduplicated the same way: separate `complex_*` / `solvent_*` transformations of one mapping collapse to the protein-containing one, which runs both legs.

---

## Running independent replicas

Running the same edge again gives an independent replica: velocities and the Langevin random seed are drawn fresh every run. To get several replicas, run the same job several times. Give each run a `--replica` id and its own `--output-dir`:

```bash
# job.sh: one SLURM array task per edge, the replica id comes from the environment
REP=${REP:-0}
i=$SLURM_ARRAY_TASK_ID
python run_nonequilibrium_switching.py --ligand-network $LN --protein $PDB --shared-settings $SS \
    --transformation-index $i --replica $REP \
    --output-dir results_switching/edge_$i/rep_$REP/
```

```bash
N=$(python run_nonequilibrium_switching.py --ligand-network $LN --protein $PDB --count-edges)
for REP in 0 1 2; do
    sbatch --array=0-$((N-1)) --export=ALL,REP=$REP job.sh
done
```

The submissions can run at the same time. To analyze, pass every replica directory:

```bash
python analyze_results.py results_switching/edge_*/rep_*/ \
    --experimental tyk2_experimental.csv --target-name TYK2 --output-dir plots_switching/
```

How the replicas are combined is described in [Replicas](#replicas). Use at least 3 replicas per edge so the SEM means something. The same flags work for `run_nonequilibrium_cycling.py`.

- **Output-directory guard.** Both run scripts refuse to start if `--output-dir` already has results, meaning `run_info.json` or a `protocol_result.json` at the top level or in `complex/` or `solvent/`. Two runs can't silently overwrite each other this way. Pass `--overwrite` to replace results on purpose. A failed run that left only `shared/` and `scratch/` isn't blocked, so you can rerun it in the same directory.
- **Provenance.** Besides `replica`, `run_info.json` records `hostname`, `finished_at` and, under SLURM, `slurm.job_id`, `slurm.array_job_id` and `slurm.array_task_id`. That's enough to trace any result back to its job, for example with `sacct -j <job_id>`.
- **Repeated replica ids.** Each run directory counts as one sample, so two directories with the same `replica` id are still counted separately. The analysis prints a warning when that happens.

---

## Full example workflows

### NEQ Switching

```bash
# 1. Plan the alchemical network
python run_nonequilibrium_switching.py \
    --molecules ligands.sdf \
    --protein receptor.pdb \
    --network-json network.json \
    --plan-only \
    --num-switches 50 \
    --neq-steps 5000 \
    --platform CUDA

# 2. Run each edge (parallelise across GPUs / job array)
for i in 0 1 2 3; do
    python run_nonequilibrium_switching.py \
        --network-json network.json \
        --transformation-index $i \
        --platform CUDA \
        --output-dir results/edge_$i/
done

# 3. (Optional) Build trajectories for inspection
python make_switching_trajectory.py results/edge_0/ --out-dir viz/edge_0/

# 4. Analyze all results
python analyze_results.py results/edge_*/ \
    --experimental exp_dg.csv \
    --method-name "NEQ Switching" \
    --target-name "TYK2" \
    --output-dir plots/
```

### NEQ Cycling

```bash
# 1. Plan the alchemical network
python run_nonequilibrium_cycling.py \
    --molecules ligands.sdf \
    --protein receptor.pdb \
    --network-json network_cycling.json \
    --plan-only \
    --num-cycles 50 \
    --neq-steps 12500 \
    --platform CUDA

# 2. Run each edge (parallelise across GPUs / job array)
for i in 0 1 2 3; do
    python run_nonequilibrium_cycling.py \
        --network-json network_cycling.json \
        --transformation-index $i \
        --platform CUDA \
        --output-dir results_cycling/edge_$i/
done

# 3. Analyze all results
python analyze_results.py results_cycling/edge_*/ \
    --experimental exp_dg.csv \
    --method-name "NEQ Cycling" \
    --target-name "TYK2" \
    --output-dir plots_cycling/
```
