"""Shape descriptors for an organic template that is not in the data set, computed with RDKit.

The data set stores conformer-averaged values. Here conformers are embedded, relaxed with MMFF94 and averaged the same way;
`tests/test_synthesis.py` checks the result against the stored values of known templates.
"""
import numpy as np


def _axes(xyz):
    """Extent of the molecule along its second and first principal direction, the order used in the data set."""
    x = xyz - xyz.mean(0)
    extent = np.ptp(x @ np.linalg.svd(x, full_matrices=False)[2].T, axis=0)
    return extent[1], extent[0]


def describe(smiles, names, seed=0, conformers=20):
    """(descriptors in the order of `names`, 2048-bit Morgan fingerprint) of a SMILES string."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem, Descriptors, Descriptors3D, rdFreeSASA, rdFingerprintGenerator, rdMolDescriptors
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"not a valid SMILES string: {smiles!r}")
    fingerprint = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048).GetFingerprintAsNumPy(mol).astype(np.uint8)
    solid = Chem.AddHs(mol)
    options = AllChem.ETKDGv3()
    options.randomSeed = int(seed) + 1
    options.useRandomCoords = True
    found = list(AllChem.EmbedMultipleConfs(solid, conformers, options))
    if not found:
        raise ValueError(f"no three-dimensional structure found for {smiles!r}")
    if AllChem.MMFFHasAllMoleculeParams(solid):
        AllChem.MMFFOptimizeMoleculeConfs(solid, maxIters=2000)
    radii = rdFreeSASA.classifyAtoms(solid)
    if min(radii) <= 0:
        table = Chem.GetPeriodicTable()
        radii = [table.GetRvdw(a.GetAtomicNum()) for a in solid.GetAtoms()]
    per = {k: [] for k in ("asphericity", "axes0", "axes1", "sasa", "npr1", "npr2", "pmi1", "pmi2", "pmi3", "spherocity", "volume")}
    for c in found:
        a = _axes(solid.GetConformer(c).GetPositions())
        for k, v in dict(asphericity=Descriptors3D.Asphericity(solid, confId=c), axes0=a[0], axes1=a[1], sasa=rdFreeSASA.CalcSASA(solid, radii, confIdx=c),
                         npr1=Descriptors3D.NPR1(solid, confId=c), npr2=Descriptors3D.NPR2(solid, confId=c), pmi1=Descriptors3D.PMI1(solid, confId=c),
                         pmi2=Descriptors3D.PMI2(solid, confId=c), pmi3=Descriptors3D.PMI3(solid, confId=c),
                         spherocity=Descriptors3D.SpherocityIndex(solid, confId=c), volume=AllChem.ComputeMolVolume(solid, confId=c)).items():
            per[k].append(v)
    m = {k: float(np.mean(v)) for k, v in per.items()}
    value = {"asphericity_mean_0": m["asphericity"], "axes_mean_0": m["axes0"], "axes_mean_1": m["axes1"], "formal_charge": Chem.GetFormalCharge(mol),
             "free_sasa_mean_0": m["sasa"], "mol_weight": Descriptors.MolWt(mol), "npr1_mean_0": m["npr1"], "npr2_mean_0": m["npr2"],
             "num_rot_bonds_mean_0": rdMolDescriptors.CalcNumRotatableBonds(mol), "pmi1_mean_0": m["pmi1"], "pmi2_mean_0": m["pmi2"],
             "pmi3_mean_0": m["pmi3"], "spherocity_index_mean_0": m["spherocity"], "volume_mean_0": m["volume"]}
    unknown = [n for n in names if n not in value]
    if unknown:
        raise KeyError(f"no recipe for descriptors {unknown}")
    return np.array([value[n] for n in names]), fingerprint
