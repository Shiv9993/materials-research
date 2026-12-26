# Research log

Short notes, newest part last. Finished results with all details are in [REPORT.md](REPORT.md).

## The question

Build something for materials research that beats three MIT works by as much as possible, if possible by 99 %.

| MIT work | What it does | Paper | Code and data used |
|---|---|---|---|
| DiffSyn | An AI proposes recipes for zeolites, crystals with tiny pores | [arXiv 2509.17094](https://arxiv.org/abs/2509.17094) | [zeosyn_gen](https://github.com/eltonpan/zeosyn_gen): 23,000 published recipes and DiffSyn's own answers |
| Self-driving lab (Buonassisi group) | A robot touches thin films and measures them without help | [arXiv 2411.09892](https://arxiv.org/abs/2411.09892), [2106.01309](https://arxiv.org/abs/2106.01309) | [SDCNN](https://github.com/PV-Lab/SDCNN), [Benchmarking](https://github.com/PV-Lab/Benchmarking) |
| CSAIL composites | A search finds patterns of hard and soft material that are stiff and tough | [arXiv 2302.01078](https://arxiv.org/abs/2302.01078) | no code published, simulator and search rebuilt from the paper |

## Part 1: what can be 99 % better? (25 December 2026)

* **Accuracy of recipes cannot.** Published recipes for the same material differ from each other. Two random halves of one material's recipes are
  0.144 apart; a 99 % better score would need 0.004.
* **Time, waste and simulation work can.** So these are measured everywhere, next to accuracy.
* **Rule for every test:** choose the method on other data, freeze it, then open the test data once.

## Part 2: recipes, against DiffSyn (25 December)

* **Idea.** Do not invent recipes. Weigh the published ones by how close their zeolite, template and chemistry are to the request.
* **Result on DiffSyn's own test set.** Distance to published recipes 0.378 against 0.424 (11 % better). Training 157 s on a CPU against 51 h on a
  GPU, 1,000 recipes in 0.03 s against 2 min (both 99.9 % less).
* **Not better:** the Al/P ratio, and zeolites that no recipe in the training data mentions.

## Part 3: self-driving lab (25 December)

* **Route of the probe.** The best route can be computed and proven. Travel above the minimum: 0.014 % against 3.99 % (99.7 % less).
* **Contacts.** The distance to the film's edge gives every allowed contact, so nothing has to be trained. On MIT's 36 example shapes their network
  puts 27 of 108 contacts off the film, ours none. Part 5 repeats this on real films.
* **Next experiment.** An average over many Gaussian processes needs 5 to 21 % fewer experiments on three data sets not used for tuning. No 99 % here:
  the information has to come from somewhere.

## Part 4: composites, against CSAIL (25 and 26 December)

* **First idea: cheap tests before expensive ones.** Small and coarse simulations sort out most designs. Against the standard method NSGA-II this saves
  99.3 % of the simulation work, against CSAIL's search 92.8 %.
* **Second idea: remember.** Designs that were good on 36 other materials are tried first on a new one. Against CSAIL's search this saves 99.4 % of the
  work and 99.9 % of the time (median over five new materials). 20 of 25 searches save at least 99 %.
* **Honest limits.** Most of that comes from the memory, which cost the work of six CSAIL searches, once. One of the five materials stays below 99 %.
  Everything is simulation; MIT also printed and broke real samples.
* **Dead ends.** The weights of MIT's network could not be downloaded at first; the project owner supplied them later (part 5). A change of one
  part in a million can send a crack another way, so every winning design was simulated twice; the result did not change.

## Part 5: contacts on MIT's real films (26 December 2026)

* **Question.** Does our contact placement also work on MIT's real films, not only on drawn shapes?
* **Data.** The authors' own files, supplied by the project owner: 10,000 outlines of real films, and the network's 922 million weights.
  Both were opened in a way that cannot run code hidden in them.
* **Test.** Three contacts per film with a 4.5 mm probe. A contact counts if every pixel under the probe lies on the film (the paper's rule).

| Method | Valid contacts | Films with all three valid | Time per film |
|---|---|---|---|
| MIT's network, as in its example notebook | 77.9 % | 53.3 % | 49 ms |
| MIT's network, best of four settings I tried | 92.0 % | 83.8 % | 50 ms |
| **Ours** (all 10,000 films, 30,000 contacts) | **100 %** | **100 %** | 8 ms |

* The network saw 70 % of these films in training, which can only help it. It ran on 1,000 films, 3,000 contacts per setting.
* Repeat: `python benchmarks/mit_films.py network IMAGES WEIGHTS` and `... ours IMAGES`.

## Part 6: a finder for fast reactions (in progress)

* **Goal.** Type in starting materials or a wanted material, get the reactions that can happen, fastest first, within seconds. With a
  simulation of the course and with published recipes. Find out how often the answers are right on cases the model has not seen.
* **Two ways to be fast.** Most solid-state recipes need hours in a furnace. Some mixtures release so much heat that the reaction, once lit,
  runs through the whole pellet by itself in seconds ("self-propagating high-temperature synthesis", SHS).

### Sources

| What | From | Size | Licence |
|---|---|---|---|
| Computed energies, three methods | Materials Project, release 2026-09-28, [open bucket](https://registry.opendata.aws/materials-project/) | 150,000 to 180,000 entries each | CC BY 4.0 |
| Measured formation energies | [Wang et al.](https://doi.org/10.1038/s41598-021-94550-5), [Kim et al.](https://doi.org/10.1038/sdata.2017.162), CRC table in the package `chemicals` | 2,517 compounds | open tables |
| Heat capacity, melting, gases | NASA Glenn coefficients in the package `cantera` | 382 condensed phases, 748 gases | public domain, BSD |
| Published furnace recipes | [Kononova et al.](https://doi.org/10.1038/s41597-019-0224-1), version 2020-07-13 | 31,782 recipes from 23,434 papers | open data set |
| Papers on reactions that run in seconds | [OpenAlex](https://openalex.org), titles and abstracts | 22,399 papers | CC0 |

### Findings so far

* Computed formation energies are off by 0.06 eV per atom (r²SCAN) or 0.08 (GGA+U) in the typical case, and sometimes by more than 0.5.
  A few entries of the 2025 summary release are plainly wrong, so energies come from the newer release split by method.
* A correction learned from measured compounds halves the typical error to 0.034 eV per atom on compounds it has not seen
  (trees; 10-fold test, whole chemical systems held back).
* The old rule "a mixture burns by itself if it heats itself to 1,800 K" is wrong for soft compounds: Bi₂Te₃ runs by itself at 860 K. Better:
  the heat must melt the component that melts first ([Su et al. 2014](https://doi.org/10.1038/ncomms5908)).
