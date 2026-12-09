"""
Standalone script to run feflow's NonEquilibriumCyclingProtocol.

By default this runs a tiny benzene -> toluene transformation in vacuum
(using the small-molecule data bundled with `gufe`'s test suite), so it
works out of the box with no external input files. Pass --ligand-a/-b
(and optionally --protein) to run your own transformation instead.

Usage
-----
    python run_nonequilibrium_cycling.py
    python run_nonequilibrium_cycling.py --num-cycles 5 --eq-steps 1000 --neq-steps 1000
    python run_nonequilibrium_cycling.py \\
        --ligand-a ligA.sdf --ligand-b ligB.sdf --protein protein.pdb --solvate \\
        --platform CUDA --output-dir results/
    python run_nonequilibrium_cycling.py \\
        --molecules ligands.sdf --protein protein.pdb \\
        --transformation-index 0 --platform CUDA --output-dir results/
    python run_nonequilibrium_cycling.py \\
        --molecules ligands.sdf --protein protein.pdb \\
        --network-json network.json --plan-only
    python run_nonequilibrium_cycling.py \\
        --network-json network.json --transformation-index 1 --platform CUDA
    python run_nonequilibrium_cycling.py \\
        --ligand-network ligand_network.graphml --protein protein.pdb \\
        --transformation-index 3 --platform CUDA
"""

import argparse
import contextlib
from functools import partial
import json
from pathlib import Path
import sys

from rdkit import Chem
from gufe import tokenization
import gufe
import openfe
import kartograf
from kartograf.filters import (
    filter_ringbreak_changes,
    filter_ringsize_changes,
    filter_whole_rings_only,
)
from openff.toolkit import RDKitToolkitWrapper, AmberToolsToolkitWrapper
from openff.toolkit.utils.nagl_wrapper import NAGLToolkitWrapper
from openff.toolkit.utils.toolkit_registry import toolkit_registry_manager, ToolkitRegistry
from openff.units import unit
from feflow.settings.nonequilibrium_cycling import NonEquilibriumCyclingSettings

from neq_shared_settings import apply_shared_settings, load_shared_settings, shared_settings_summary


def _apply_cli_overrides(
    base_settings,
    *,
    platform,
    temperature,
    eq_steps,
    neq_steps,
    num_cycles,
    traj_save_frequency,
    work_save_frequency,
    shared=None,
):
    """
    Return a new NonEquilibriumCyclingSettings built from *base_settings*, with the
    shared settings (see neq_shared_settings.py) applied first and then only the
    explicitly provided CLI overrides.

    Reconstructing the object (rather than mutating it in place) ensures that
    sub-model mutations can't be silently dropped by a frozen sub-model and that
    the traj_save_frequency / work_save_frequency consistency validator runs on
    the final combined values.
    """
    shared_changes = apply_shared_settings(base_settings, shared or {})

    def base(name):
        return shared_changes.get(name, getattr(base_settings, name))

    int_updates = {}
    if eq_steps is not None:
        int_updates["equilibrium_steps"] = eq_steps
    if neq_steps is not None:
        int_updates["nonequilibrium_steps"] = neq_steps
    integrator_settings = (
        base("integrator_settings").model_copy(update=int_updates)
        if int_updates else base("integrator_settings")
    )

    thermo_settings = (
        base("thermo_settings").model_copy(update={"temperature": temperature * unit.kelvin})
        if temperature is not None else base("thermo_settings")
    )

    engine_settings = (
        base("engine_settings").model_copy(update={"compute_platform": platform})
        if platform is not None else base("engine_settings")
    )

    return NonEquilibriumCyclingSettings(
        forcefield_settings=base("forcefield_settings"),
        thermo_settings=thermo_settings,
        solvation_settings=base("solvation_settings"),
        partial_charge_settings=base("partial_charge_settings"),
        alchemical_settings=base("alchemical_settings"),
        integrator_settings=integrator_settings,
        engine_settings=engine_settings,
        lambda_functions=base("lambda_functions"),
        forcefield_cache=base("forcefield_cache"),
        num_cycles=num_cycles if num_cycles is not None else base_settings.num_cycles,
        traj_save_frequency=(
            traj_save_frequency if traj_save_frequency is not None
            else base_settings.traj_save_frequency
        ),
        work_save_frequency=(
            work_save_frequency if work_save_frequency is not None
            else base_settings.work_save_frequency
        ),
        setup_minimize=base("setup_minimize"),
        store_minimized_pdb=base("store_minimized_pdb"),
        atom_selection_expression=base_settings.atom_selection_expression,
    )


def _run_phase(protocol, state_a, state_b, mapping, output_dir, label):
    """Run one phase of the NEQ cycling protocol and return the ProtocolResult."""
    from gufe.protocols.protocoldag import execute_DAG

    dag = protocol.create(
        stateA=state_a,
        stateB=state_b,
        mapping=mapping,
        name=f"NEQ cycling run ({label})",
    )
    shared = output_dir / "shared"
    scratch = output_dir / "scratch"
    shared.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)

    print(
        f"  [{label}] Running {protocol.settings.num_cycles} cycle replicate(s) "
        f"on platform={protocol.settings.engine_settings.compute_platform} ..."
    )
    dag_result = execute_DAG(
        dag,
        shared_basedir=shared,
        scratch_basedir=scratch,
        keep_shared=True,
        keep_scratch=True,
    )

    if not dag_result.ok():
        print(f"Protocol DAG execution FAILED for {label} phase:")
        for failure in dag_result.protocol_unit_failures:
            print(f"  - {failure.name}: {failure.exception}")
        raise SystemExit(1)

    return protocol.gather([dag_result])


def _get_ligand_name(chemical_system):
    """Return the name of the SmallMoleculeComponent in a ChemicalSystem, or 'unknown'."""
    from gufe import SmallMoleculeComponent
    for comp in chemical_system.components.values():
        if isinstance(comp, SmallMoleculeComponent):
            return comp.name
    return "unknown"


def build_default_benzene_toluene_systems():
    """Benzene -> toluene in vacuum, using gufe's bundled test molecules."""
    from importlib.resources import files, as_file

    source = files("gufe.tests.data").joinpath("benzene_modifications.sdf")
    with as_file(source) as f:
        supp = Chem.SDMolSupplier(str(f), removeHs=False)
        mols = {m.GetProp("_Name"): m for m in supp}

    benzene = gufe.SmallMoleculeComponent(mols["benzene"])
    toluene = gufe.SmallMoleculeComponent(mols["toluene"])

    state_a = gufe.ChemicalSystem({"ligand": benzene})
    state_b = gufe.ChemicalSystem({"ligand": toluene})
    return state_a, state_b, benzene, toluene


def build_mapping(component_a, component_b):
    """Atom mapping between two SmallMoleculeComponents via Kartograf."""
    atom_mapper = kartograf.KartografAtomMapper()
    return next(atom_mapper.suggest_mappings(component_a, component_b))


def gen_charges(smc, method="am1bcc"):
    """Assign partial charges using am1bcc (RDKit + AmberTools) or nagl (NAGLToolkitWrapper)."""
    offmol = smc.to_openff()
    if method == "nagl":
        import openff.nagl_models
        model_path = openff.nagl_models.list_available_nagl_models()[-1]
        registry = ToolkitRegistry([NAGLToolkitWrapper(), RDKitToolkitWrapper()])
        with toolkit_registry_manager(registry):
            offmol.assign_partial_charges(str(model_path), use_conformers=offmol.conformers)
    else:
        registry = ToolkitRegistry([RDKitToolkitWrapper(), AmberToolsToolkitWrapper()])
        with toolkit_registry_manager(registry):
            offmol.assign_partial_charges(method, use_conformers=offmol.conformers)
    return openfe.SmallMoleculeComponent.from_openff(offmol)


def gen_ligand_network(smcs):
    """Generate a LOMAP ligand network with Kartograf atom mapping."""
    mapping_filters = [
        filter_ringbreak_changes,
        filter_ringsize_changes,
        filter_whole_rings_only,
    ]
    mapper = kartograf.KartografAtomMapper(
        atom_map_hydrogens=True,
        additional_mapping_filter_functions=mapping_filters,
    )
    scorer = partial(openfe.lomap_scorers.default_lomap_score, charge_changes_score=0.1)
    ligand_network = openfe.ligand_network_planning.generate_lomap_network(
        molecules=smcs, mappers=mapper, scorer=scorer
    )
    if not ligand_network.is_connected():
        raise ValueError("Generated ligand network is not connected.")
    return ligand_network


def plan_alchemical_network(molecules_path, protein_path, protocol, charge_method="am1bcc"):
    """Load a multi-ligand SDF, build a LOMAP network, return the full AlchemicalNetwork."""
    rdmols = [m for m in Chem.SDMolSupplier(str(molecules_path), removeHs=False)]
    smcs = [openfe.SmallMoleculeComponent.from_rdkit(m) for m in rdmols]

    method_label = "NAGL" if charge_method == "nagl" else "AM1BCC (AmberTools)"
    print(f"Generating {method_label} partial charges for {len(smcs)} ligand(s)...")
    smcs = [gen_charges(smc, method=charge_method) for smc in smcs]

    ligand_network = gen_ligand_network(smcs)
    print(f"Ligand network has {len(ligand_network.edges)} edge(s).")
    return build_alchemical_network(ligand_network, protein_path, protocol)


def load_ligand_network(path):
    """
    Load a protocol-independent LigandNetwork (ligands + atom mappings) from either
    GraphML or gufe's JSON serialization (``LigandNetwork.to_json``).
    """
    with open(path) as f:
        text = f.read()
    if text.lstrip().startswith("<"):
        return openfe.LigandNetwork.from_graphml(text)
    network = tokenization.GufeTokenizable.from_json(content=text)
    if not isinstance(network, openfe.LigandNetwork):
        hint = "; use --network-json for AlchemicalNetwork files" if isinstance(network, openfe.AlchemicalNetwork) else ""
        raise ValueError(f"{path} contains a {type(network).__name__}, not a LigandNetwork{hint}")
    return network


def build_alchemical_network(ligand_network, protein_path, protocol):
    """Build an AlchemicalNetwork with one solvated (optionally protein-containing) transformation per mapping."""
    edges = list(ligand_network.edges)
    solvent = gufe.SolventComponent(positive_ion="Na", negative_ion="Cl")
    protein = gufe.ProteinComponent.from_pdb_file(protein_path) if protein_path else None

    transformations = []
    for mapping in edges:
        comp_a = mapping.componentA
        comp_b = mapping.componentB
        components_a = {"ligand": comp_a, "solvent": solvent}
        components_b = {"ligand": comp_b, "solvent": solvent}
        if protein is not None:
            components_a["protein"] = protein
            components_b["protein"] = protein
        transformations.append(
            openfe.Transformation(
                stateA=openfe.ChemicalSystem(components_a),
                stateB=openfe.ChemicalSystem(components_b),
                mapping=mapping,
                protocol=protocol,
                name=f"{comp_a.name}_{comp_b.name}",
            )
        )

    return openfe.AlchemicalNetwork(transformations)


def save_alchemical_network(network, path):
    with open(path, "w") as f:
        json.dump(network.to_dict(), f, cls=tokenization.JSON_HANDLER.encoder)


def load_alchemical_network(path):
    """
    Load an AlchemicalNetwork from JSON, in either the to_dict format written by
    --network-json or gufe's ``to_json`` (keyed-chain) format.
    """
    with open(path) as f:
        text = f.read()
    raw = json.loads(text)
    if isinstance(raw, list):  # gufe to_json() keyed-chain format
        network = tokenization.GufeTokenizable.from_json(content=text)
        found = type(network).__name__
    else:
        found = raw.get("__qualname__", "unknown object") if isinstance(raw, dict) else "unknown object"
        network = (
            openfe.AlchemicalNetwork.from_dict(json.loads(text, cls=tokenization.JSON_HANDLER.decoder))
            if found == "AlchemicalNetwork" else None
        )
    if not isinstance(network, openfe.AlchemicalNetwork):
        hint = "; use --ligand-network for LigandNetwork files" if found == "LigandNetwork" else ""
        raise ValueError(f"{path} contains a {found}, not an AlchemicalNetwork{hint}")
    return network


def ordered_edges(network):
    """
    Return the network's transformations in a reproducible order, one per atom mapping.

    ``AlchemicalNetwork.edges`` is a frozenset whose iteration order depends on
    Python's per-process string hash seed, so indexing it directly selects a
    different transformation in every process. Sorting by ``mapping.key`` (a
    content hash of the two ligands and their atom map) gives the same order in
    every process and for every protocol, provided the mappings are the same.

    Transformations sharing a mapping (e.g. separate ``complex_*`` / ``solvent_*``
    legs) are collapsed to one, preferring the one that contains a protein, since
    a protein-containing transformation runs both legs.
    """
    by_mapping = {}
    for transformation in network.edges:
        by_mapping.setdefault(str(transformation.mapping.key), []).append(transformation)
    return [
        min(
            by_mapping[mapping_key],
            key=lambda t: ("protein" not in t.stateA.components, str(t.key)),
        )
        for mapping_key in sorted(by_mapping)
    ]


def build_custom_systems(ligand_a_path, ligand_b_path, protein_path, solvate):
    ligand_a = gufe.SmallMoleculeComponent.from_sdf_file(ligand_a_path)
    ligand_b = gufe.SmallMoleculeComponent.from_sdf_file(ligand_b_path)

    components_a = {"ligand": ligand_a}
    components_b = {"ligand": ligand_b}

    if protein_path:
        protein = gufe.ProteinComponent.from_pdb_file(protein_path)
        components_a["protein"] = protein
        components_b["protein"] = protein

    if solvate or protein_path:
        solvent = gufe.SolventComponent(positive_ion="Na", negative_ion="Cl")
        components_a["solvent"] = solvent
        components_b["solvent"] = solvent

    state_a = gufe.ChemicalSystem(components_a)
    state_b = gufe.ChemicalSystem(components_b)
    return state_a, state_b, ligand_a, ligand_b


def _load_or_plan_network(args, protocol):
    """
    Build the network from --ligand-network, or load it from --network-json if it
    exists, otherwise plan it from --molecules.
    """
    if args.ligand_network:
        print(f"Loading ligand network from {args.ligand_network} ...")
        if not args.protein:
            print("  No --protein given: transformations will be solvent-only (single phase).")
        return build_alchemical_network(load_ligand_network(args.ligand_network), args.protein, protocol)

    network_json = Path(args.network_json) if args.network_json else None

    if args.molecules and (args.plan_only or not (network_json and network_json.exists())):
        alchemical_network = plan_alchemical_network(
            args.molecules, args.protein, protocol, charge_method=args.charge_method
        )
        if network_json:
            save_alchemical_network(alchemical_network, network_json)
            print(f"Alchemical network saved to {network_json}")
        return alchemical_network

    print(f"Loading alchemical network from {network_json} ...")
    return load_alchemical_network(network_json)


RESULT_FILES = ("run_info.json", "protocol_result.json",
                "complex/protocol_result.json", "solvent/protocol_result.json")


def _check_output_dir_free(output_dir, overwrite):
    """Refuse to reuse an output dir that already holds results (e.g. another replica)."""
    existing = [f for f in RESULT_FILES if (output_dir / f).exists()]
    if existing and not overwrite:
        raise SystemExit(
            f"{output_dir} already contains results ({', '.join(existing)}).\n"
            "Each replica needs its own --output-dir (e.g. .../edge_<i>/rep_<n>); "
            "pass --overwrite to replace them."
        )


def _provenance():
    """Where/when this run happened, for telling replicas apart."""
    import datetime
    import os
    import socket

    slurm = {k: os.environ[v] for k, v in (
        ("job_id", "SLURM_JOB_ID"),
        ("array_job_id", "SLURM_ARRAY_JOB_ID"),
        ("array_task_id", "SLURM_ARRAY_TASK_ID"),
    ) if v in os.environ}
    return {
        "hostname": socket.gethostname(),
        "finished_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "slurm": slurm or None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--molecules", type=str, default=None, help="SDF file with multiple ligands; triggers network planning mode")
    parser.add_argument("--network-json", type=str, default=None, help="Path to save/load the alchemical network JSON; if the file exists it is loaded instead of replanning")
    parser.add_argument("--ligand-network", type=str, default=None, help="Ligand network file, GraphML or gufe JSON (LigandNetwork.to_json): ligands + atom mappings, no protocol. to build transformations from with this script's protocol; use the same file for cycling and switching to run identical edges. Combine with --protein for two-phase RBFE")
    parser.add_argument("--plan-only", action="store_true", help="Plan the alchemical network and save it (requires --molecules), then exit without running")
    parser.add_argument("--ligand-a", type=str, default=None, help="SDF file for ligand A (single-pair mode)")
    parser.add_argument("--ligand-b", type=str, default=None, help="SDF file for ligand B (single-pair mode)")
    parser.add_argument("--protein", type=str, default=None, help="PDB file for a shared protein component")
    parser.add_argument("--solvate", action="store_true", help="Add a NaCl solvent component (forced on if --protein is given)")
    parser.add_argument("--transformation-index", type=int, default=0, help="Index of the transformation to run from the network (network mode only). Edges are ordered reproducibly by atom-mapping key, so indexes 0..N-1 cover every edge exactly once")
    parser.add_argument("--count-edges", action="store_true", help="Print the number of runnable edges N in the network to stdout (for sizing job arrays) and exit")
    parser.add_argument("--charge-method", type=str, default="am1bcc", choices=["am1bcc", "nagl"], help="Partial charge method used when planning the network (default: am1bcc)")

    parser.add_argument("--shared-settings", type=str, default=None, help="JSON file of settings shared with the NEQ switching script (force field, temperature, solvation, ...; see neq_shared_settings.py). Pass the same file to both scripts for a like-for-like comparison. Applied on top of the protocol defaults or the network JSON's embedded settings; explicit CLI flags still take precedence")
    parser.add_argument("--num-cycles", type=int, default=None, help="Number of independent NEQ cycle replicates (default: inherited from network JSON if loading, otherwise the protocol default)")
    parser.add_argument("--eq-steps", type=int, default=None, help="Equilibration steps at each lambda endpoint per cycle (default: inherited from network JSON if loading, otherwise the protocol default)")
    parser.add_argument("--neq-steps", type=int, default=None, help="Nonequilibrium switching steps per half-cycle (default: inherited from network JSON if loading, otherwise the protocol default)")
    parser.add_argument("--temperature", type=float, default=None, help="Temperature in kelvin (default: inherited from network JSON if loading, otherwise the protocol default)")
    parser.add_argument("--platform", type=str, default=None, choices=["CPU", "CUDA", "OpenCL", "HIP"], help="OpenMM compute platform (default: inherited from network JSON if loading, otherwise the protocol default)")
    parser.add_argument("--traj-save-frequency", type=int, default=None, help="Trajectory save frequency in coarse steps; must be a multiple of --work-save-frequency (default: protocol default)")
    parser.add_argument("--work-save-frequency", type=int, default=None, help="Work save frequency in coarse steps; must divide --traj-save-frequency evenly (default: protocol default)")
    parser.add_argument("--output-dir", type=str, default="neq_cycling_run", help="Directory for shared/scratch protocol outputs")
    parser.add_argument("--replica", type=int, default=0, help="Replica id recorded in run_info.json; give each independent repeat of an edge its own id and --output-dir (default: 0)")
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing existing results in --output-dir (refused by default to protect other replicas)")

    args = parser.parse_args()

    network_mode = bool(args.molecules or args.network_json or args.ligand_network)
    if network_mode and (args.ligand_a or args.ligand_b):
        parser.error("--molecules / --network-json / --ligand-network cannot be combined with --ligand-a / --ligand-b")
    if args.ligand_network and (args.molecules or args.network_json):
        parser.error("--ligand-network cannot be combined with --molecules / --network-json")
    if args.plan_only and not args.molecules:
        parser.error("--plan-only requires --molecules")
    if args.count_edges and not network_mode:
        parser.error("--count-edges requires --molecules, --network-json or --ligand-network")

    from feflow.protocols.nonequilibrium_cycling import NonEquilibriumCyclingProtocol

    # Validation errors in the shared-settings file (unknown fields, wrong units)
    # surface here; pydantic's ValidationError is a ValueError.
    try:
        shared = load_shared_settings(args.shared_settings)
        settings = _apply_cli_overrides(
            NonEquilibriumCyclingProtocol.default_settings(),
            shared=shared,
            platform=args.platform,
            temperature=args.temperature,
            eq_steps=args.eq_steps,
            neq_steps=args.neq_steps,
            num_cycles=args.num_cycles,
            traj_save_frequency=args.traj_save_frequency,
            work_save_frequency=args.work_save_frequency,
        )
    except (OSError, ValueError) as e:
        parser.error(f"invalid settings: {e}")
    protocol = NonEquilibriumCyclingProtocol(settings=settings)

    edge_index = None
    if network_mode:
        # With --count-edges, stdout must carry only the count, so progress messages go to stderr.
        try:
            with contextlib.redirect_stdout(sys.stderr) if args.count_edges else contextlib.nullcontext():
                alchemical_network = _load_or_plan_network(args, protocol)
        except ValueError as e:
            parser.error(str(e))
        edges = ordered_edges(alchemical_network)

        if args.count_edges:
            print(len(edges))
            return

        if args.plan_only:
            print(
                f"Network has {len(alchemical_network.edges)} transformation(s), "
                f"{len(edges)} runnable edge(s) (indexes 0..{len(edges) - 1}). Done (--plan-only)."
            )
            return

        edge_index = args.transformation_index
        if not 0 <= edge_index < len(edges):
            raise SystemExit(
                f"--transformation-index {args.transformation_index} is out of range "
                f"(network has {len(edges)} edge(s))."
            )
        selected = edges[args.transformation_index]
        state_a = selected.stateA
        state_b = selected.stateB
        mapping = selected.mapping

        settings = _apply_cli_overrides(
            selected.protocol.settings,
            shared=shared,
            platform=args.platform,
            temperature=args.temperature,
            eq_steps=args.eq_steps,
            neq_steps=args.neq_steps,
            num_cycles=args.num_cycles,
            traj_save_frequency=args.traj_save_frequency,
            work_save_frequency=args.work_save_frequency,
        )
        protocol = NonEquilibriumCyclingProtocol(settings=settings)

    elif args.ligand_a or args.ligand_b:
        if not (args.ligand_a and args.ligand_b):
            parser.error("--ligand-a and --ligand-b must be given together")
        state_a, state_b, comp_a, comp_b = build_custom_systems(
            args.ligand_a, args.ligand_b, args.protein, args.solvate
        )
        mapping = build_mapping(comp_a, comp_b)
    else:
        state_a, state_b, comp_a, comp_b = build_default_benzene_toluene_systems()
        mapping = build_mapping(comp_a, comp_b)

    import numpy as np

    output_dir = Path(args.output_dir)
    _check_output_dir_free(output_dir, args.overwrite)
    output_dir.mkdir(parents=True, exist_ok=True)

    ligand_a_name = _get_ligand_name(state_a)
    ligand_b_name = _get_ligand_name(state_b)

    has_protein = "protein" in state_a.components
    has_solvent = "solvent" in state_a.components

    if has_protein and has_solvent:
        # Two-phase RBFE: complex leg and solvent leg run separately.
        # ΔΔG_binding = ΔG_complex - ΔG_solvent
        phases = ["complex", "solvent"]

        complex_result = _run_phase(
            protocol, state_a, state_b, mapping, output_dir / "complex", "complex"
        )
        complex_result.to_json(output_dir / "complex" / "protocol_result.json")

        solvent_a = gufe.ChemicalSystem(
            {k: v for k, v in state_a.components.items() if k != "protein"}
        )
        solvent_b = gufe.ChemicalSystem(
            {k: v for k, v in state_b.components.items() if k != "protein"}
        )
        solvent_result = _run_phase(
            protocol, solvent_a, solvent_b, mapping, output_dir / "solvent", "solvent"
        )
        solvent_result.to_json(output_dir / "solvent" / "protocol_result.json")

        ddg_complex = complex_result.get_estimate().to("kcal/mol")
        ddg_solvent = solvent_result.get_estimate().to("kcal/mol")
        unc_complex = complex_result.get_uncertainty().to("kcal/mol")
        unc_solvent = solvent_result.get_uncertainty().to("kcal/mol")
        ddg = ddg_complex - ddg_solvent
        unc = np.sqrt(unc_complex.magnitude**2 + unc_solvent.magnitude**2) * unc_complex.units

        print(f"\n  ΔG complex:  {ddg_complex:.4f}  ±  {unc_complex:.4f}")
        print(f"  ΔG solvent:  {ddg_solvent:.4f}  ±  {unc_solvent:.4f}")
        print(f"  ΔΔG binding: {ddg:.4f}  ±  {unc:.4f}")
    else:
        phases = ["single"]
        result = _run_phase(protocol, state_a, state_b, mapping, output_dir, "single")
        result_json = output_dir / "protocol_result.json"
        result.to_json(result_json)
        ddg = result.get_estimate().to("kcal/mol")
        unc = result.get_uncertainty().to("kcal/mol")
        print(f"\n  ddG estimate:    {ddg:.4f}")
        print(f"  ddG uncertainty: {unc:.4f}")

    run_info = {
        "ligand_a": ligand_a_name,
        "ligand_b": ligand_b_name,
        "phases": phases,
        "protocol": type(protocol).__name__,
        # Protocol-independent identity of the edge: pair cycling/switching results on this.
        "mapping_key": str(mapping.key),
        "edge_index": edge_index,
        # Independent repeat of this edge; analysis treats each run dir as one sample.
        "replica": args.replica,
        **_provenance(),
        # Effective settings shared with the switching protocol; should match across protocols.
        "shared_settings": shared_settings_summary(protocol.settings),
    }
    run_info_path = output_dir / "run_info.json"
    with open(run_info_path, "w") as fh:
        json.dump(run_info, fh, indent=2)

    print(f"\nOutputs written to: {output_dir.resolve()}")
    print(f"Run info: {run_info_path}")


if __name__ == "__main__":
    main()
