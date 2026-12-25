# Report: matengine against three MIT works

This report says what was compared, how, what came out, and where the new model is not better.
Every number is produced by a script in `benchmarks/` and stored in `results/`.

| MIT work | Measure | MIT | this work | Gap |
|---|---|---|---|---|
| DiffSyn | Distance between proposed and published recipes | 0.424 | **0.378** | 10.8 % lower |
| | Training time | 51 h on a GPU | **157 s on two CPU threads** | **99.9 % less** |
| | Time for 1,000 recipes | about 2 min on a GPU | **about 0.03 s on a CPU** | **99.98 % less** |
| Thin-film lab | Travel of the probe above the proven minimum | 3.99 % | **0.014 %** | **99.7 % less** |
| | Contacts that leave the film, on the authors' own 36 example shapes | 27 of 108 | **0 of 108** | none left |
| | Experiments to find 80 % of the best materials, on the three data sets not used for tuning | 28, 38, 137 | **22, 36, 126** | 5 to 21 % fewer |
| CSAIL composites | Simulation work to reach NSGA-II's result after 20,000 simulations | 20,000 | **143** | **99.3 % less** |
| | Simulation work to reach the result of CSAIL's own search, NMO, after 3.5 GPU hours | 983 | **71** | 92.8 % less |

**In short:** the gap reaches 99 % in training time, answer time, wasted travel and simulation work against NSGA-II. It does not reach 99 % in
accuracy, in the number of laboratory experiments, or against CSAIL's own search.

## What "99 % better" can and cannot mean

**Accuracy: impossible.** DiffSyn's main score is a distance between predicted and published recipes. Published recipes for the *same*
material already differ from each other. On 146 test materials with at least four recipes, one random half of a material's own recipes
is 0.144 away from the other half. DiffSyn is 0.365 away and ours 0.339. A 99 % lower score would be 0.004, far below what the
published recipes themselves reach. On the 83 materials described in several papers, the other papers' recipes for the same material
score 0.506, DiffSyn 0.557 and ours 0.535. (`benchmarks/synthesis_floor.py`)

**Cost and waste: possible.** Computing time, the number of expensive simulations, avoidable travel of a robot and avoidable failures
can fall by 99 %. The report states which of these did and which did not.

## 1. Synthesis recipes, against DiffSyn

**Their work.** DiffSyn (Pan et al.) is a diffusion model that proposes gel composition, temperature and time for a zeolite and an
organic template. It is trained on about 23,000 literature recipes (ZeoSyn).

**This work.** A small attention model weighs the published recipes: the closer a recipe's zeolite, template and chemistry are to the
request, the larger its weight. Samples are therefore real recipes, each with a DOI, and cannot contradict themselves. The model is
trained to minimise a proper score (energy score) while part of the evidence is hidden, so that it learns to work without exact matches.

**Protocol.** Same data, same split, same 372 test materials and the same scoring code as DiffSyn. The scoring code was first checked: it
reproduces the scores of DiffSyn's released predictions (distance 0.4237, precision 0.660, recall 0.898 and all twelve error values).
All design choices were made by cross-validation on the training data. The model was then frozen, committed, and scored once on the
test split.

![Change of every error against DiffSyn](img/recipes.png)

| Test score, 372 materials | ours | DiffSyn | change (95 % interval) |
|---|---|---|---|
| Distance to published recipes (Wasserstein, lower is better) | **0.378** | 0.424 | −10.8 % (−18.9 to −2.3) |
| Coverage F1 (higher is better) | **0.804** | 0.761 | +5.7 % (+4.1 to +7.3) |
| CRPS (lower is better; cannot be gamed by collapsed predictions) | **0.119** | 0.129 | −7.6 % (−14.4 to −0.5) |
| Recipes whose own ratios contradict each other | **0 %** | 0.42 % | |
| Training | **157 s on two CPU threads** | 51 h on an RTX A5000 | 99.9 % less time |
| 1,000 recipes | **about 0.03 s on a CPU** | about 2 min on a GPU | 99.98 % less time |

With the validation recipes added to the training data, as one would do in use, the distance falls to 0.364 (−14.2 %, −22.6 to −5.3).

**Where it is not better.**

* Of the twelve single-parameter errors, eight are lower and four are not. The Al/P error is clearly higher (0.131 against 0.099,
  interval +7 to +65 %). Si/Ge, K/T and Si/Al are within noise.
* For the 18 test materials whose *zeolite* never occurs in training there is no gain (distance 0.813 against 0.783).
  For the 63 materials with an unseen *template* the gain is −10 %, but the interval includes zero.
* 75 % of the test recipes come from papers that also contributed training recipes. This holds for DiffSyn as well. On the 45
  materials where that is not so, the difference is −6 % and not significant.
* It only proposes recipes that were published for some material. It cannot invent a new composition.
* The time comparison uses DiffSyn's published figures, not a re-run.

## 2. Self-driving lab, against Siemenn, Buonassisi et al.

The task description also names the Gómez-Bombarelli group. I found no thin-film self-driving-lab paper from that group (they
co-author DiffSyn), so the comparison is with the MIT thin-film lab of Buonassisi's group.

### Probe route

**Their work.** A robot visits 105 contact points on 35 films. The route comes from Dijkstra's algorithm with random noise.

**This work.** A travelling-salesman search (Or-opt with random restarts) plus an independent proof of the shortest possible length
by integer programming.

| 115 arrays of 105 points | ours | their planner, best noise level | plain Dijkstra |
|---|---|---|---|
| Travel above the proven minimum, mean | **0.014 %** | 3.99 % | 14.2 % |
| Arrays solved to the proven minimum | **104 of 115** | 0 | 0 |
| Median length | **352.6 mm** | 365.9 mm | 400.7 mm |
| Time per plan, same CPU | **31 ms** | 73 ms | |

**99.7 % of the avoidable travel is gone** (95 % interval 99.4 to 99.9). The whole route gets only 3.8 % shorter, because their planner
was already within 4 % of the minimum. The paper's own median, 381.7 mm, matches its planner at a lower noise level (379.9 mm at 0.02);
I compare with the best of five levels.

### Contact placement

**Their work.** A neural network (921 million parameters with the default settings of their code) places three probe contacts per film.
The median success rate is about 86 % (read from their Fig. 4c), at 0.77 ms per film on a V100.

**This work.** The best poses follow directly from the distance to the film's edge, computed exactly. No training is needed.

| Error of the detected outline | 0 | 0.1 mm | 0.2 mm | 0.3 mm | 0.4 mm |
|---|---|---|---|---|---|
| Contacts fully on the film | **100 %** | 100 % | 99.6 % | 97.9 % | 94.5 % |

3,000 contacts on 1,000 films per column, 12 ms per film on one CPU core. This is slower than their network on its GPU.

**Like for like.** The authors' repository contains a picture of their network's answers on 36 example shapes made by their own formula, from
round to star-shaped. `benchmarks/mit_example.py` reads shapes and contacts from that picture, runs our method on the same shapes and
applies their rule to both: a contact is valid if every pixel under the probe lies on the film.

| 36 example shapes of the authors, 108 contacts | ours | their network |
|---|---|---|
| Contacts that leave the film | **0** | 27 (24 of them by more than two pixels) |
| Pairs of contacts that cross each other | **0 of 108** | 28 of 108 |
| Film within 0.6 mm of a contact | **40 %** | 30 % |

![Contacts of MIT's network and of this work on the authors' example shapes](img/contacts.png)

On 3,600 random versions of these shapes, 0 of our 10,800 contacts are invalid. This holds by construction as long as the outline of the film
is known exactly; the table before shows what happens when it is not.

**Limits.** Their film images and network weights are on a server that refused this machine, so the films in the first table are synthetic and
the network could not be run again. The star shapes are an extreme test: on real films their network succeeds more often (about 86 %).
Reading contacts from a picture is accurate to about half a pixel; a second reading gave 28 invalid contacts instead of 27.

### Choosing the next experiment

**Their work.** Liang, Buonassisi et al. compared planners on five experimental data sets. Their best is a Gaussian process with one length
scale per variable.

**This work.** The same kind of model, but averaged over 256 parameter settings weighted by the evidence instead of one fitted setting, and with
less exploration.

**Check of the baseline.** The authors published one saved run, made with a single length scale for all variables. My copy of that variant
finds the same number of top materials within 0.8 of 30 at every checkpoint from 20 to 160 experiments, which is within statistical error.
The table uses their stronger variant, with one length scale per variable. On the same data set it needs 137 experiments where the
published run needs 164, so it is the harder one to beat.

| Mean experiments to find 80 % of the top 5 % of materials, 50 runs | ours | MIT Gaussian process | MIT random forest | change against the better one (95 % interval) |
|---|---|---|---|---|
| Conductive polymer (used for tuning) | **47.3** | 60.6 | 55.3 | −14.5 % (−19.8 to −8.5) |
| Silver nanoparticles (used for tuning) | **23.5** | 28.6 | 38.3 | −17.8 % (−23.2 to −11.7) |
| 3D-printed lines | **22.1** | 28.1 | 39.1 | −21.2 % (−30.2 to −11.2) |
| Perovskite stability | **35.8** | 37.7 | 45.8 | −5.2 % (−14.0 to +3.7) |
| Crossed barrels | **126.3** | 136.8 | 140.9 | −7.7 % (−12.4 to −2.5) |

![Experiments needed on five data sets](img/experiments.png)

The settings were chosen on two data sets and frozen before the other three were run. On those three the gain is 5 to 21 %. The 5 % on
perovskites could be chance. This is a real saving in laboratory time, but nowhere near 99 %: with noisy data and 94 to 600 candidates, a
large part of the experiments is needed to learn anything at all.

## 3. Stiff and tough composites, against the CSAIL pipeline

**Their work.** Li, Matusik et al. (Science Advances 2024) search 20x20-pixel patterns of a rigid and a soft material for the best
trade-offs between stiffness and toughness. Toughness comes from a fracture simulation of a notched specimen. Their search, NMO, trains
two neural networks on all simulations so far, lets an evolutionary algorithm (NSGA-II) run on the networks and simulates the ten
most promising designs, again and again. The score is the *hypervolume*: the area under the best trade-offs found so far. In the paper
NMO needs 1,830 to 4,990 simulations to reach what NSGA-II reaches after 20,000.

**This work.** The planner in `matengine/composites/planner.py` rests on four ideas.

* *Cheap tests that keep the physics.* A narrow specimen pulled 80 times faster costs 1/125 of a full test, a wider one pulled 20 times
  faster 1/27. The height and both halves of the specimen are kept. That matters: see the table below.
* *Screening.* A Gaussian process predicts the toughness of designs nobody has tested. Each batch of cheap tests is chosen from
  thousands of new variants bred over several generations. Their stiffness is computed, not predicted.
* *Large steps.* In most variants a whole rectangle of the pattern changes at once: filled, striped, its blocks grown or shrunk, or
  copied from elsewhere. 30 % of every batch is tested whatever the model says, because the model underrates what it has not seen.
* *Distrust.* More Gaussian processes learn how each test differs from the next better one. Full tests go to the designs that are
  expected to extend the verified front most, and **only full tests count as results**.

| Cheap test, compared with the full test | Cost | Full / cheap toughness, designs tuned to the mirrored test | Correlation on them | Full / cheap, random designs |
|---|---|---|---|---|
| Upper half, mirrored, 20 times faster | 3.6 % | 0.56 | 0.76 | 0.64 |
| Half the height, 20 times faster | 3.8 % | 0.55 | 0.77 | 0.55 |
| Full size, 20 times faster | 6.5 % | 0.75 | 0.93 | 0.69 |
| 60 % of the width, 20 times faster (used) | 3.5 % | 1.08 | 0.92 | 0.92 |
| 40 % of the width, 80 times faster (used) | 0.7 % | 0.84 | 0.90 | 0.65 |

Halving the height, or simulating one half and mirroring it, looks harmless on random designs. But a search quickly finds designs that
are only good in such a test. (`benchmarks/cheap_tests.py`)

**The simulator had to be rebuilt.** The authors did not publish code, so `matengine/composites/simulator.py` is written from their
description, and a GPU version of it (`gpu.py`) runs the comparison. Checks:

* a uniform bar gives the prescribed stiffness within 0.1 %, and the direct stiffness solver agrees with an independent sparse solver
  to 5·10⁻¹³ and with the time-stepping simulator to 0.4 %;
* the toughness of the uniform rigid and interface materials matches the paper's calibrated values within 0.2 %;
* on twelve random designs the cheap tests agree between GPU and CPU within 0.2 %. For the full test the median difference is 0.6 % and
  the largest 16 %: a rounding difference can send a crack another way. The second simulation below deals with that.

The paper does not list its fitted constants. Mine lie inside its published ranges. The failure threshold of the soft material is the
least certain: the toughness of a pure soft bar jumps between 0.03 and 0.07 MPa (paper: 0.054) depending on whether a last filament breaks.
**Absolute values are therefore not comparable with the paper; all three searches below run on the same rebuilt simulator.**

![Hypervolume against simulation work](img/composites.png)

**Result.** Work is counted in average full simulations of NSGA-II and includes every cheap test. The planner was frozen and committed
before its ten final searches started.

| Mean hypervolume (10¹⁵ N²/m⁴) after the work of | 50 | 100 | 200 | at the end | Work to reach NSGA-II's final level | Work to reach NMO's final level |
|---|---|---|---|---|---|---|
| NSGA-II, 4 runs | 1.44 | 1.60 | 1.83 | **4.44** after 20,000 | 20,000 | 9,238 |
| MIT's NMO, 4 runs of 3.5 GPU hours | 2.03 | 2.54 | 3.34 | **3.93** after 983 | not reached | **983** |
| This work, 10 runs | 3.52 | 4.20 | 4.60 | 4.80 after 276 | **143** | **71** |

* **Against NSGA-II: 99.3 % less simulation work.** Five of the 10 searches get there with less than 1 % of its work, four need 202 to 274 and one did not get there within 276. Resampling the runs
  gives a 95 % interval from 99.6 % down to an unknown lower end, because 3 % of the resampled means do not reach the level within the work of 276 simulations.
* **Against NMO: 92.8 % less**, measured at the level NMO had reached when its time ran out. That is a clear gain but not 99 %. NMO's runs
  stopped after 1,278 to 1,421 simulations instead of the 5,000 the paper allows, because retraining the networks takes longer every
  round. One of the four runs passed NSGA-II's level early, after the work of 119 simulations; the other three never did.
* **Luck counts in every search.** A search picks designs whose simulation went well. I therefore simulated the 391 winning designs of all
  runs again with the CPU version. 12 % of them change by more than 10 %. NSGA-II falls from 4.44 to 4.19 and NMO from 3.96 to 3.70,
  while this work, after the work of 200 simulations, stays at 4.60. By these second values, NSGA-II's final
  level takes this work 119 simulations of work (99.4 % less) and NMO's 61 (94.6 % less).
* **Planning takes time too.** Until it reaches NSGA-II's level, the planner thinks for 490 seconds on one CPU core. The simulations themselves
  take a T4 GPU about 96 seconds when it is fully used, against 3.7 hours for NSGA-II. In elapsed time the saving is about 96 %, not 99 %.

**What to keep in mind.** The settings of the planner were chosen on the same simulator with other random seeds; NMO and NSGA-II use the paper's
settings. The large steps were added after I had looked at the best designs of my own development runs and of NSGA-II's first two runs. No
design was copied. NSGA-II starts a new simulation whenever one finishes, instead of in generations. Where the paper is silent on NMO's
networks (strides, padding, scaling), I chose.

## Limits

* **Simulation is not experiment.** The composite results rest on a rebuilt simulator. No specimen was printed or pulled. The search
  exploits what the benchmark allows: its best designs are tuned to where the notch sits. Shifting the pattern by half a tile halves
  their toughness.
* **Recipes are suggestions.** The model ranks published recipes. It does not check safety, cost or feasibility, and it is no better than
  DiffSyn for zeolites that no training recipe mentions.
* **The lab results are computed, not run on a robot.** Films and point arrays are synthetic; the experiment planner was tested on
  published data sets, not in a live campaign.
* **Baselines.** DiffSyn's predictions are the authors' own. The planners of the self-driving lab and of CSAIL were re-implemented from
  their papers, because no runnable code was published for them. Where a paper leaves a detail open, I had to choose.
* **One team, one pass.** Nobody else has checked these results. Everything needed to do so is in the repository.

## Sources

* DiffSyn: Pan et al., [arXiv 2509.17094](https://arxiv.org/abs/2509.17094), [Nature Computational Science](https://www.nature.com/articles/s43588-025-00949-9),
  [code and data](https://github.com/eltonpan/zeosyn_gen)
* Self-driving lab: Siemenn et al., [arXiv 2411.09892](https://arxiv.org/abs/2411.09892), [code](https://github.com/PV-Lab/SDCNN)
* Choice of experiments: Liang et al., [arXiv 2106.01309](https://arxiv.org/abs/2106.01309), [data](https://github.com/PV-Lab/Benchmarking)
* Composites: Li et al., [arXiv 2302.01078](https://arxiv.org/abs/2302.01078), [Science Advances](https://pmc.ncbi.nlm.nih.gov/articles/PMC10836719/)
