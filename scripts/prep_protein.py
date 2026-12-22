import sys
from pdbfixer import PDBFixer
from openmm.app import PDBFile

inp, out = sys.argv[1], sys.argv[2]
fixer = PDBFixer(filename=inp)
print("chains:", [c.id for c in fixer.topology.chains()])
print("atoms before:", fixer.topology.getNumAtoms())

fixer.removeHeterogens(keepWater=False)

fixer.findMissingResidues()
print("gaps found:", fixer.missingResidues)
fixer.missingResidues = {}          # do NOT model missing loops - keeps numbering

fixer.findMissingAtoms()
print("residues missing side-chain atoms:", len(fixer.missingAtoms))
fixer.addMissingAtoms()
fixer.addMissingHydrogens(7.4)

PDBFile.writeFile(fixer.topology, fixer.positions, open(out, "w"), keepIds=True)
print("atoms after prep:", fixer.topology.getNumAtoms())

first = min(r.id for ch in fixer.topology.chains() for r in ch.residues())
last  = max(r.id for ch in fixer.topology.chains() for r in ch.residues())
print("residue id range after prep:", first, "-", last)
