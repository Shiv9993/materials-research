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

## Part 6: a finder for fast reactions (26 December 2026)

* **Goal.** Type in a wanted material or a few powders and get the reactions that can happen, fastest first, within seconds. With a simulation
  of the course and with published recipes. Then find out how often the answers are right on reactions the finder has not seen.
* **Two ways to be fast.** Most solids are made in a furnace for hours or days. Some mixtures release so much heat that the reaction, once lit,
  runs through the whole pellet by itself in seconds ("self-propagating high-temperature synthesis", SHS). Others do so after some preheating.

### Sources

| What | From | Size | Licence |
|---|---|---|---|
| Computed energies, three methods | Materials Project, release 2026-09-28, [open bucket](https://registry.opendata.aws/materials-project/) | 150,000 to 180,000 entries each | CC BY 4.0 |
| Stiffness (for entropy) | Materials Project, elasticity | about 12,000 materials | CC BY 4.0 |
| Measured formation energies | [Wang et al.](https://doi.org/10.1038/s41598-021-94550-5), [Kim et al.](https://doi.org/10.1038/sdata.2017.162), CRC table in the package `chemicals` | 2,517 compounds | open tables |
| Heat capacity, melting, gases | NASA Glenn coefficients in the package `cantera` | 382 condensed phases, 748 gases | public domain, BSD |
| Published furnace recipes | [Kononova et al.](https://doi.org/10.1038/s41597-019-0224-1), version 2020-07-13 | 31,782 recipes from 23,434 papers | open data set |
| Papers on reactions that run in seconds | [OpenAlex](https://openalex.org), titles and abstracts | 22,399 papers | CC0 |
| Recipes for the second sealed test | [Open Materials Guide](https://huggingface.co/datasets/iknow-lab/open-materials-guide-2024) | 17,667 recipes | CC BY 4.0 |

### How it works

1. **A table of 38,932 real materials** with energy, heat content, entropy and melting point: measured where a measurement exists, otherwise
   computed and corrected, each with its own error estimate. No invented compounds.
2. **All balanced reactions** between everyday starting materials that give the wanted product, or everything the given powders can turn into.
3. **The temperature the mixture reaches by itself**, from the energy balance with melting and boiling.
4. **The rule.** Fast needs a fuel (a solid element or alloy) or two salts that swap partners. It also needs heat: 1,800 K (Merzhanov's old rule) or
   enough to melt the component that melts first ([Su et al. 2014](https://doi.org/10.1038/ncomms5908)). Everything else is a furnace job.
5. **"Sure"** means: the answer stays the same if the heat is off by two standard errors and the limits by 7 %.
6. **A simulated pellet**, 3 cm long, that is lit at one end: does the front run through, how fast, how hot.

### Findings

* Computed formation energies are off by 0.06 eV per atom (r²SCAN) or 0.08 (GGA+U) in the typical case, and sometimes by more than 0.5.
  A few entries of the 2025 summary release are plainly wrong, so energies come from the newer release split by method.
* A correction learned from measured compounds halves the typical error to 0.034 eV per atom on compounds it has not seen
  (trees; 10-fold test, whole chemical systems held back).
* The old rule "a mixture burns by itself if it heats itself to 1,800 K" is wrong for soft compounds: Bi₂Te₃ runs by itself at 860 K. Better:
  the heat must melt the component that melts first ([Su et al. 2014](https://doi.org/10.1038/ncomms5908)).

### How good the parts are, on data they were not fitted to

| Part | Typical error |
|---|---|
| Energy of a compound that was never measured | 0.034 eV per atom; 90 % within 0.126 |
| Heat content | 6 % |
| Entropy | 1.7 J per mol of atoms and K |
| Melting point | 15 % |
| Temperature a mixture reaches by itself, 25 published values | 5 % |
| Which way 40,000 random reactions run, one compound treated as never measured | 95.5 % right; 99.4 % right in the 84 % of cases marked sure |
| Usual furnace temperature | 150 °C |
| Front speed | factor 1.4, one in five beyond 2.5 (its scale was fitted on these 20 values) |

### Seconds or furnace? The main test

| Step | Reactions | Right | Right when "sure" |
|---|---|---|---|
| Development list (used to set the rule) | 2,258 | 99.8 % | 1,845 of 1,845 |
| First sealed test, rule committed before (`d29afc1`) | 120 | **114 (95.0 %)** | 98 of 101 |
| *One correction: nothing is fast without a fuel or a salt exchange* | | | |
| Second sealed test, new reactions, rule committed before (`95b57f2`) | 135 | **135 (100 %)** | 119 of 119 |

* 135 right answers in a row prove at least 97.2 %, not 99 %. For a proof of 99 % about 380 would be needed.
* Everything together: 2,506 of 2,513 (99.7 %), but most of these set the rule, so this is not a test.
* The furnace half is the easier one: most furnace recipes contain no fuel at all.
* 15 mixtures that contain a fuel but, according to papers, do not burn without help: 13 judged right. Wrong: Nb₂Al and MgB₂.
* "By itself" or "only after preheating" is only an estimate: 45 of 52 (87 %).

### Does it find what is known?

* For 155 of 162 materials that papers have burned, it offers a surely fast way. The paper's own mixture is among the answers in 158 of 231 cases;
  it often prefers another one.
* From the paper's starting materials it finds the paper's product in 229 of 229 cases, as first answer in 162.
* It calls 147 of 154 unseen furnace recipes possible. When it is sure of the direction, 95 of 98 are right.
* Time per question: 0.05 s to make a material, 0.1 s for a mixture (typical), 3 s at worst.

### Days become seconds?

* 626 materials usually take a day or more in the furnace. For 348 of them the finder is sure of a mixture that burns through in seconds.
* Papers I know of have burned 3 of the 348 (Cu₂ZnSnS₄, Gd₂Ti₂O₇, CuCr₂O₄). The other 345 are predictions: nobody seems to have tried, or it
  failed and was not published. Long furnace runs are sometimes meant to grow crystals, which burning cannot do.

### Mistakes found and corrected

* **Furnace times were too long at first.** Ball milling for a day and drying had been counted. Now only the hottest heating step counts:
  Nb₂AlC takes 1 h, not 24 h. Before that, 816 instead of 626 materials seemed to take a day.
* **A violent mixture was hidden at the end of the list.** Thermite (aluminium and iron oxide) now comes first, as a warning, without weights.
* **The finder suggested chlorine and fluorine gas.** Both are left out now, and bromine too.
* **Compositions that somebody had asked for turned up in later answers** as if they were known materials. Found by the test that compares the
  Python and the JavaScript version.

### Safety

Left out: organic chemistry, explosives and strong oxidisers, azides, cyanides, halogen gases, radioactive elements. Mixtures that would throw out
molten or burning material are never suggested. Every answer has safety notes. It is a tool for trained people in a proper lab.

### The page

`web/` holds the same finder in JavaScript, with a pellet that can be lit, preheated and diluted. It runs in the browser without a server.
580 questions gave the same answers as the Python version (2,498 reactions, 101 simulated pellets).

Repeat all of this: `python benchmarks/reactions.py published` (also: `offered`, `possible`, `days`, `web`), about two minutes in all.
