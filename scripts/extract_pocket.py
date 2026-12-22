import json, sys
import numpy as np
from Bio.PDB import PDBParser

prot, lig, out, cutoff = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
p = PDBParser(QUIET=True)

lig_atoms = np.array([a.coord for a in p.get_structure("l", lig).get_atoms()
                      if a.element != "H"])
if len(lig_atoms) == 0:
    sys.exit("no ligand atoms found - check the ligand file")

residues = []
for res in p.get_structure("p", prot).get_residues():
    if res.id[0] != " ":
        continue
    coords = np.array([a.coord for a in res if a.element != "H"])
    if len(coords) == 0:
        continue
    d = np.linalg.norm(coords[:, None, :] - lig_atoms[None, :, :], axis=-1).min()
    if d < cutoff:
        residues.append({"chain": res.parent.id, "resi": res.id[1],
                         "resn": res.resname, "min_dist": round(float(d), 2)})

residues.sort(key=lambda r: (r["chain"], r["resi"]))
json.dump({"cutoff_A": cutoff, "n_ligand_atoms": int(len(lig_atoms)),
           "n_residues": len(residues), "residues": residues},
          open(out, "w"), indent=2)
print(f"{len(lig_atoms)} ligand heavy atoms  <- must be 29")
print(f"{len(residues)} residues within {cutoff} A")
print(", ".join(f"{r['resn']}{r['resi']}" for r in residues))
