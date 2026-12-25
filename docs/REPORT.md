# Report: matengine against three MIT works

This report says what was compared, how, what came out, and where the new model is not better.
Every number is produced by a script in `benchmarks/` and stored in `results/`.

@@SUMMARY@@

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

@@COMPOSITES@@
