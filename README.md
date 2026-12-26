# matengine

Fast, checkable models for three jobs in materials research. Each one is measured against the MIT work it builds on.

| Job | MIT work it is measured against | Gap |
|---|---|---|
| Suggest synthesis recipes for zeolites | [DiffSyn](https://github.com/eltonpan/zeosyn_gen) | **99.9 % less training time** and **99.98 % less time per answer**, with recipes 11 % closer to the published ones |
| Plan the route of a contact probe | [self-driving lab for thin films](https://github.com/PV-Lab/SDCNN) | **99.7 % less avoidable travel**; 104 of 115 routes proven shortest |
| Choose the next experiment | [planners of the same lab](https://github.com/PV-Lab/Benchmarking) | 5 to 21 % fewer experiments on data sets not used for tuning |
| Find stiff and tough composites | [CSAIL's search](https://pmc.ncbi.nlm.nih.gov/articles/PMC10836719/) | **99.4 % less simulation work** and 99.9 % less time than CSAIL's own NMO, on five materials that are not in its memory of 36 others; 88 to 93 % less work when it starts from nothing |

The gap is 99 % in computing cost and in waste. It is not 99 % in accuracy, and it cannot be: published recipes for the same material differ
from each other too much. The memory for composites took as much work as six runs of NMO, once; it comes with this package.

All of this is computed: on published data, on synthetic films and on a rebuilt simulator. MIT's groups also built and tested real samples.
The full comparison, with the cases where the new model is *not* better, is in [docs/REPORT.md](docs/REPORT.md).

## Install

```bash
git clone <this repository> && cd materials-research
pip install -e .                 # add ".[benchmarks]" to re-run the comparisons, ".[gpu]" for fracture simulations on an NVIDIA GPU
```

Python 3.10 or newer. Everything except the large composite benchmarks runs on a laptop CPU.

## Use

**Suggest synthesis recipes** for a zeolite framework and an organic template (SMILES). Every suggestion is a published recipe with its source.

```bash
python -m matengine recipe CHA "C[N+](C)(C)C12CC3CC(CC(C3)C1)C2" -n 5
```

The template may be new to the literature; its shape is then computed on the fly. Treat suggestions for unseen materials as a starting
point for a chemist, not as an instruction: the model ranks what others did and does not check safety or feasibility.

**Choose the next experiment.** The CSV has one row per candidate; the result column (the last one) is empty where nothing was measured.

```bash
python -m matengine next results.csv --maximise -n 3
```

**Plan a probe route** through points given as x, y in a CSV, with a proof of how short it could be.

```bash
python -m matengine route contacts.csv --prove
```

**Pick a stiff and tough pattern** of a rigid and a soft material. The library holds the best designs of all searches, each simulated twice.

```bash
python -m matengine composite --stiffness 0.8 --save pattern.csv      # toughest known pattern with at least 0.8 GPa
python -m matengine composite --simulate pattern.csv                  # check any 20 x 20 pattern of 0 and 1 yourself, about 20 s
```

**Design a composite of your own two materials.** Describe them in a JSON file, in SI units and in the order soft, rigid, interface. What you
leave out keeps the value of the calibrated material. The planner remembers searches on 36 other materials and needs about four minutes on a
laptop.

```bash
echo '{"modulus": [2e6, 8e8, 3e8], "strength": [2e5, 5e6, 5e7]}' > mine.json
python -m matengine design mine.json --save designs                   # best trade-offs found, one 20 x 20 pattern per file
```

`modulus` is Young's modulus (Pa), `strength` the strain energy at which the material fails (J/m³). `stiffness`, `poisson` and `damping` work
the same way.

From Python:

```python
from matengine.synthesis import Recipes, RecipeModel, Structures      # recipe model
from matengine.lab.experiments import ExperimentPlanner               # next experiment
from matengine.lab import contacts, exact, route                      # contact placement, proof, route
from matengine.composites.planner import Search                       # composite search
from matengine.composites.experience import Experience, Recall        # the same with a memory of earlier searches
```

## Reproduce

```bash
python -m pytest                                                      # about two minutes
git clone https://github.com/eltonpan/zeosyn_gen                      # DiffSyn's released predictions
python benchmarks/synthesis.py test --diffsyn zeosyn_gen              # recipes against DiffSyn
python benchmarks/synthesis_report.py
python benchmarks/synthesis_floor.py --diffsyn zeosyn_gen
python benchmarks/lab.py route && python benchmarks/lab.py contacts   # self-driving lab
python benchmarks/experiments.py p3ht --workers 4                     # also: agnp autoam perovskite crossed_barrel, then: summary
python benchmarks/cheap_tests.py                                      # which cheap fracture tests can be trusted, 10 minutes on 4 cores
python benchmarks/composites.py nsga2 --seeds 0 1 2 3                 # composites; needs a GPU, about 3.5 hours per seed on a T4
python benchmarks/composites.py nmo --seeds 0 1 2 3 --hours 7
python benchmarks/composites.py ours --seeds 0 1 2 3 4 5 6 7 8 9 --processes 4
python benchmarks/composites.py summary && python benchmarks/composites.py library
python benchmarks/new_materials.py nmo                                # new materials: NMO from scratch, two at a time on two GPUs, 3.3 hours each
python benchmarks/new_materials.py ours --device cuda                 # the planner with memory; also: known, scratch, again, then: summary
python benchmarks/experience.py --help                                # how the memory was built, days on 4 cores
python benchmarks/figures.py
```

Results are saved in `results/`, trained models in `models/`. Data sources and licences: [THIRD_PARTY.md](THIRD_PARTY.md).
