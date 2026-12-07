"""
Settings shared by the NEQ cycling and NEQ switching scripts.

Both run scripts accept ``--shared-settings FILE``: a JSON file with the physical
settings that must be identical for a like-for-like comparison of the two
protocols (force field, thermodynamic state, solvation, charges, alchemical
treatment, engine, lambda schedule and the integrator fields both protocols
honour). Protocol-specific knobs (step counts, number of cycles/switches, save
frequencies, snapshots) stay as per-script CLI flags.

Quantities are given as strings with units, e.g. ``"300 kelvin"`` or ``"4 fs"``,
and are validated by the protocol's own settings models, so typos in field
names or wrong units are rejected.

Example::

    {
      "forcefield_settings": {"small_molecule_forcefield": "openff-2.2.0"},
      "thermo_settings": {"temperature": "300 kelvin", "pressure": "1 bar"},
      "integrator_settings": {"timestep": "4 fs"}
    }
"""

import json

# Sections present with the same type in both protocols' settings.
SHARED_SECTIONS = (
    "forcefield_settings",
    "thermo_settings",
    "solvation_settings",
    "partial_charge_settings",
    "alchemical_settings",
    "engine_settings",
)

# The integrator settings classes differ between protocols; only these fields
# exist in both and are actually used by both.
SHARED_INTEGRATOR_FIELDS = ("timestep", "splitting", "barostat", "barostat_frequency", "remove_com")

# Top-level (non-section) settings shared by both protocols.
SHARED_TOP_LEVEL = ("lambda_functions", "forcefield_cache", "setup_minimize", "store_minimized_pdb")


def load_shared_settings(path):
    """Read and check a shared-settings JSON file. Returns a dict, or {} if path is None."""
    if path is None:
        return {}
    with open(path) as f:
        shared = json.load(f)

    allowed = set(SHARED_SECTIONS) | {"integrator_settings"} | set(SHARED_TOP_LEVEL)
    unknown = set(shared) - allowed
    if unknown:
        raise ValueError(
            f"{path}: unsupported key(s) {sorted(unknown)}. Allowed: {sorted(allowed)}. "
            "Protocol-specific settings (steps, num_cycles/num_switches, save frequencies) "
            "are set with each script's CLI flags."
        )
    for section in (*SHARED_SECTIONS, "integrator_settings"):
        if section in shared and not isinstance(shared[section], dict):
            raise ValueError(f"{path}: '{section}' must be an object of field: value pairs")

    integrator = shared.get("integrator_settings", {})
    bad = set(integrator) - set(SHARED_INTEGRATOR_FIELDS)
    if bad:
        hint = ""
        if "collision_rate" in bad:
            hint = (
                " collision_rate is not configurable for NEQ cycling (it always uses the "
                "openmmtools default, 1/ps), so it cannot be matched through this file."
            )
        raise ValueError(
            f"{path}: integrator_settings field(s) {sorted(bad)} are not shared by both "
            f"protocols. Allowed: {list(SHARED_INTEGRATOR_FIELDS)}.{hint}"
        )
    return shared


def _updated(model, updates):
    """Return a validated copy of a settings sub-model with *updates* applied."""
    if not updates:
        return model
    return type(model).model_validate({**dict(model), **updates})


def apply_shared_settings(settings, shared):
    """
    Return the keyword arguments for rebuilding *settings* with the shared
    settings applied: {field_name: new_value} for every field that changes.
    Sections are validated with the protocol's own models.
    """
    changes = {}
    for section in SHARED_SECTIONS:
        if section in shared:
            changes[section] = _updated(getattr(settings, section), shared[section])
    if "integrator_settings" in shared:
        changes["integrator_settings"] = _updated(settings.integrator_settings, shared["integrator_settings"])
    for key in SHARED_TOP_LEVEL:
        if key in shared:
            changes[key] = shared[key]
    return changes


def shared_settings_summary(settings):
    """
    The effective values of every shared setting, as strings, for recording in
    run_info.json. Cycling and switching runs of the same edge should produce
    identical summaries.
    """
    summary = {}
    for section in SHARED_SECTIONS:
        summary[section] = {k: str(v) for k, v in dict(getattr(settings, section)).items()}
    summary["integrator_settings"] = {
        k: str(getattr(settings.integrator_settings, k)) for k in SHARED_INTEGRATOR_FIELDS
    }
    for key in SHARED_TOP_LEVEL:
        summary[key] = str(getattr(settings, key))
    return summary
