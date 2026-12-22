# CA-CBIM

**Curvature-Aware Continuous Budgeted Influence Maximization under Mixed Concave and Convex Responses**

Allocate a continuous budget across nodes of a directed graph. CA-CBIM uses
weighted KKT balancing for strictly concave nodes, local and secant scores
for pairwise transfers, and joint transfers to convex nodes. Candidate
updates are scored on a fixed set of reverse reachable (RR) samples.
An independent sample estimates final coverage.

## Quick start

Use Python 3.12 (tested on Windows with 3.12.16). From this directory in PowerShell:

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
~~~

On Linux or macOS use python3.12 -m venv .venv and .venv/bin/python.
All examples below use python for the interpreter in that environment.
The default run uses the included 240-node synthetic graph, budget 10,
seed 42 and 2,000 training and 2,000 evaluation samples.
Expected held-out coverage is approximately 46.6134% for this smoke test.
No original project, saved RR caches, Office software or remote service is needed.

## Reproduce a comparison

See [graph inputs](datasets/README.md) for data preparation. For example:

~~~sh
python main.py --graph datasets/web-EPA_4271_8965D.txt --setting sqrt_square --regime mixed --budgets 10 20 30 --seed 42 --train 100000 --eval 100000 --methods CA-CBIM UC UC+CD Greedy GD-CDB PGA --output outputs/epa
~~~

Use one process per graph, family, regime, cost model and seed. Each run
regenerates common RR samples with NumPy SeedSequence([seed, 1001]) for
training and SeedSequence([seed, 2001]) for evaluation. Large RR sets
can require substantial memory. Try the demo before scaling up.

| Option | Meaning |
|---|---|
| --setting sqrt_square | Exponents 0.5 and 2 with random caps in {1, 2} |
| --setting wide | Equal probability of drawing from [0.25, 1) or [1, 4), mixed only |
| --setting cim | Unit caps, quadratic / linear curves |
| --setting tcss | Unit caps, rational / linear curves |
| --regime | mixed, concave or convex. CIM and TCSS mixed proportions are 85/10/5 percent concave/linear/convex |
| --cost | standard, unit or degree. Degree caps are 1 + log(1 + outdegree) / max log(1 + outdegree), with unit caps if all degrees vanish |
| --pairs, --candidates | Pair iteration limit (150) and candidate count (15) for CA-CBIM and its variants |

### Methods and ablations

CA-CBIM uses one 1B RR-greedy start. The multi variant runs 1B, 2B and 4B
independently and selects by training coverage. The removal experiments
use the three-start reference, so compare their scores against multi.
Use the same seed, graph, sample counts and budget in each paired comparison.

~~~sh
python main.py --setting wide --methods CA-CBIM multi no-kkt no-pair no-lookahead no-bundle no-pair-secant no-secant --budgets 10 30 --output outputs/ablation
~~~

- no-kkt disables balancing and the KKT-based donor pool.
- no-pair disables pair refinement. no-bundle disables group moves.
- no-lookahead removes group moves and potential-based pair selection.
- no-pair-secant removes pair potential scoring. no-secant also substitutes
  local derivatives for the lookahead secant score. This ablation specializes
  the local solver source at runtime. Keep the solver source available.
- UC runs uniform cost selection alone. UC+CD adds coordinate descent with
  support limit min(n, ceil(20B)). Greedy ranks new coverage per saturation cost.
- GD-CDB uses probability-space steps of 0.01 and a shared cost boundary.
  PGA uses capped-simplex projection with backtracking.
- SADPEA selects fully funded nodes and may leave a budget remainder.
  Install the optional dependencies below. Its first run creates an
  embedding cache in outputs/cache. Only use locally generated caches.

The baselines use common-input adapters. Their original guarantees do not
automatically extend to heterogeneous costs or nonlinear responses.

## Outputs, plots and verification

Each run replaces scores.csv in the selected output directory and writes
one allocation per method and budget. Choose a fresh directory per run.
The CSV reports training and held-out coverage as fractions, actual spending
and elapsed optimization seconds. Timings exclude shared sampling and final
scoring, but include SADPEA preprocessing on a cache miss. They can differ
from search-only timings. NPZ files contain original node IDs, allocation c,
activation probabilities p, caps and response parameters.

~~~sh
python test_project.py
python -m pip install -r requirements-extra.txt
python main.py --methods CA-CBIM SADPEA --budgets 10 20 30 --output outputs/demo
python plot.py outputs/demo/scores.csv
~~~

The plot command generates PDF and SVG grouped bars for a single run.
The tests exercise all core methods and response families. With Web-EPA
installed they also check full-size 1B training and evaluation scores
against the archived experiment to 1e-12. The optional SADPEA run is separate.

## Source map

- method/ contains the original unified solver and RR-greedy initialization.
- experiments/engine.py contains the response generator, module switches and PGA.
- baselines/ contains the comparison implementations and shared adapters.
- main.py controls sampling, optimization, feasibility checks and output.

The SADPEA author code is based on commit a619f4808836bab72a3d9d242c77971861d02065
with guards for empty candidate sets and zero denominators. Its
[MIT license](baselines/sadpea/author/LICENSE) applies to the author code.
No project-wide license has been assigned. The repository excludes raw
research datasets, historical results, paper files and local environments.
