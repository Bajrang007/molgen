# Metric definitions - frozen in Phase 0

## Residue numbering
We use 1M17 crystal numbering throughout (protein spans 672-995).
Modern EGFR numbering = ours + 24.
  hinge methionine   MET769  (= Met793 modern)
  gatekeeper         THR766  (= Thr790 modern)
  catalytic lysine   LYS721  (= Lys745 modern)
  DFG motif          ASP831-PHE832-GLY833
Never mix the two numbering schemes. Papers mostly use modern.

## Structure
Target: EGFR kinase domain, PDB 1M17, 2.60 A, erlotinib (AQ4, 29 heavy atoms).
Missing loops (N-term tag, 965-976, 996-998) are NOT modelled - all far from pocket.
Pocket: protein residues with any heavy atom within 10 A of crystallographic erlotinib.

## Metrics
RMSD: align on protein backbone C-alpha, then measure ligand heavy atoms only.
      Report mean and max over the production portion of the trajectory.

Binding score: MM-PBSA, enthalpy only. NO normal-mode entropy term.
               Used for RANKING, never as an absolute affinity.

Hinge H-bond: donor-acceptor distance < 3.5 A and angle > 120 deg,
              to the MET769 backbone. Report as fraction of frames.

Validity:  RDKit sanitizes the perceived molecule without error.
Stability: no atom exceeds max valence; aromatic bonds count as 1.5.
Novelty:   canonical SMILES not present in the training split.

## Reporting rules
Every number carries: hardware, git commit, config hash, seed, sample count.
Timings discard the first 50 steps and are repeated 3 times; report the spread.
Numbers from laptop/Kaggle/cluster are never mixed in one plot.

## Phase 0 finding: where parameterisation runs
Tested 2026-12-22 on Kaggle: openmm 8.6.1 and openff-toolkit 0.19.1 install via pip,
but assign_partial_charges("am1bcc") fails - no AmberTools or OpenEye backend available.
Gasteiger works but is not accurate enough for binding scores.

Decision: AM1-BCC parameterisation runs on the laptop in a conda env with AmberTools.
Parameters ship to Kaggle inside the state dataset. Kaggle GPU time is spent only on
simulation. Building that conda env is a Phase 4 task, not needed before then.
