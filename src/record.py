"""The molecule record - the one contract every stage reads and writes.

Rules:
  - stages only ADD fields, never remove or repurpose
  - a molecule that dies at any stage STAYS in the table with status/fail_reason
  - changing this schema means bumping SCHEMA_VERSION and saying so out loud
"""
import pyarrow as pa

SCHEMA_VERSION = 1

SCHEMA = pa.schema([
    ("schema_version", pa.int32()),
    ("mol_id", pa.string()),
    ("epoch", pa.int32()),
    ("target_id", pa.string()),
    ("sampler_seed", pa.int64()),

    ("atom_types", pa.list_(pa.int32())),
    ("coords", pa.list_(pa.float32())),
    ("n_atoms", pa.int32()),

    ("smiles", pa.string()),
    ("rdkit_valid", pa.bool_()),
    ("posebusters_pass", pa.bool_()),
    ("pb_failed_checks", pa.list_(pa.string())),
    ("strain_energy", pa.float32()),

    ("qed", pa.float32()),
    ("sa_score", pa.float32()),
    ("mol_weight", pa.float32()),

    ("ff_name", pa.string()),
    ("param_ok", pa.bool_()),
    ("param_fail_reason", pa.string()),

    ("ns_simulated", pa.float32()),
    ("rmsd_mean_A", pa.float32()),
    ("rmsd_max_A", pa.float32()),
    ("hinge_hbond_frac", pa.float32()),
    ("dG_kcal", pa.float32()),
    ("dG_sem", pa.float32()),

    ("reward", pa.float32()),
    ("selected_for_finetune", pa.bool_()),

    ("stage_reached", pa.string()),
    ("status", pa.string()),
    ("fail_reason", pa.string()),

    ("git_commit", pa.string()),
    ("config_hash", pa.string()),
    ("device", pa.string()),
    ("stage_wall_s", pa.string()),
])
