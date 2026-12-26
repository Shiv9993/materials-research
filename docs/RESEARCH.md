# Research log

Short notes, newest part last. Finished results with all details are in [REPORT.md](REPORT.md).

## Part 1: contacts on MIT's real films (26 December 2026)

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

## Part 2: a finder for fast reactions (in progress)

* **Goal.** Type in starting materials or a wanted material, get the reactions that can happen, fastest first, within seconds. With a
  simulation of the course and with published recipes. Find out how often the answers are right on cases the model has not seen.
* **Two ways to be fast.** Most solid-state recipes need hours in a furnace. Some mixtures release so much heat that the reaction, once lit,
  runs through the whole pellet by itself in seconds ("self-propagating high-temperature synthesis", SHS).

### Sources

| What | From | Size | Licence |
|---|---|---|---|
| Computed energies, three methods | Materials Project, release 2026-09-28, [open bucket](https://registry.opendata.aws/materials-project/) | 150,000 to 180,000 entries each | CC BY 4.0 |
| Measured formation energies | [Kingsbury et al.](https://doi.org/10.1103/PhysRevMaterials.5.043803), [Kim et al.](https://doi.org/10.1038/sdata.2017.162), CRC table in the package `chemicals` | 2,517 compounds | open tables |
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
