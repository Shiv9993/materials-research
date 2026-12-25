# Third-party data

| What | Source | Licence |
|---|---|---|
| `data/synthesis/recipes.npz`, `data/synthesis/structures.npz` | [eltonpan/zeosyn_gen](https://github.com/eltonpan/zeosyn_gen) (DiffSyn; ZeoSyn recipes, structure descriptors, train/validation/test split), reformatted by `scripts/build_synthesis_data.py` | MIT |
| `data/experiments/*.csv` | [PV-Lab/Benchmarking](https://github.com/PV-Lab/Benchmarking) (Liang et al. 2021; five experimental materials data sets), copied unchanged | MIT |
| `data/experiments/mit_gp_crossed_barrel.npz` | same repository, `TopCount_collection_GP_Matern52_LCB2.npy`: the authors' own saved run of their Gaussian process, stored as integers | MIT |

## MIT licence

eltonpan/zeosyn_gen: Copyright (c) 2024 Elton Pan, Copyright (c) 2020 Phil Wang

PV-Lab/Benchmarking: Copyright (c) 2020 MIT PVLab

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Re-implemented methods

These were written from the published papers, without copying code. They serve as baselines or as the thing being improved.

| Here | Paper |
|---|---|
| `matengine/lab/route.py` (`greedy`, `noisy_greedy`) | Siemenn et al., "A Self-Supervised Robotic System for Autonomous Contact-Based Spatial Mapping of Semiconductor Properties", arXiv 2411.09892 |
| "MIT GP" and "MIT RF" in `benchmarks/experiments.py` | Liang et al., "Benchmarking the performance of Bayesian optimization across multiple experimental materials science domains", npj Comput. Mater. 2021 |
| `matengine/composites/simulator.py`, `nmo.py` and `nsga2` in `evolution.py` | Li et al., "Computational discovery of microstructured composites with optimal stiffness-toughness trade-offs", Sci. Adv. 2024 |
