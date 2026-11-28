# Prime proposal · Coordinated observation

This repository extends Ali Najib’s *Architectural Designs for Omni-Intelligence* with a two-camera observation loop and a solution for recovering finite cyclic graphs from partial measurements. It also carries forward the mathematical derivations, original CrossDL and WalkerDRL implementation, and benchmark data from TESTTEST3001. [Proposal repository](https://github.com/Ali-Al-Habsyi/CREATION-CONSTRUCTION-CYCLE-2-PRIME/tree/91bf3f655f70fdc24821dd93e531914dd456beb6) · [Prior solve](https://github.com/Ali-Al-Habsyi/TESTTEST3001/tree/5b8bfa84d2d365d245bc96519bb896d3f3956e1a)

## New results

- In the nominal 2D field, coordinated choices reduced mean loss by **39.7%** compared with independent choices using the same shared observer. The absolute reduction was **0.001611**, with a paired 95% bootstrap interval of **[0.000599, 0.002796]**. The nominal 3D comparison was inconclusive.
- A representation learned from separate shifted training fields reduced coordinated policy loss on shifted test fields by **94.4% in 2D** and **98.6% in 3D**. The expanded model raised loss on nominal fields. The test shift adds one specific wave mode.
- With full input excitation and a known sparse topology, the cyclic graph solver recovered all weights from measurements at two of five nodes. A dense counterexample changed the weights by **0.1** in Euclidean norm while leaving the measured input–output map equal to numerical precision.

![Paired coordination results and loss under nominal and shifted training](results/team/coordination-and-transfer.png)

The whiskers on the left show paired 95% bootstrap intervals. The right panel compares mean loss for the two trained representations.

[New derivations and evaluation](SOLUTION.md) · [Prior derivations](BASELINE.md) · [Source inventories](SOURCES.md)

## Reproduce

The recorded runs used Python 3.12.14, NumPy 2.3.5, and PyTorch 2.15.0+cpu with a single numerical thread on Linux.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install 'numpy==2.3.5'
python -m pip install 'torch==2.15.0+cpu' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 prime-team --output reproduced-team
```

The figure can be regenerated after installing Matplotlib with `python scripts/plot_team.py reproduced-team/summary.json reproduced-team/coordination-and-transfer.png`. Run `OPENBLAS_NUM_THREADS=1 prime-solution --output reproduced-baseline` to repeat the inherited single-observer and StarSystem runs. Passing `--website-html` with the pinned site's `index.html` also reproduces the comparison with the published values. [Pinned website source](https://github.com/Ali-Al-Habsyi/Ali-Al-Habsyi.github.io/tree/0d0f17c149e93ed54046209737f7a9dd72abc8a2)

| Output | Contents |
| --- | --- |
| [Team summary](results/team/summary.json) | Calibrations, seed splits, policy means and paired comparisons |
| [Team episodes](results/team/episodes.csv) | Scenario-level errors, sensing costs, motion, and repeated readings |
| [Graph identification](results/team/identification.json) | Sparse weight recovery and the dense non-identifiability example |
| [Prior benchmark data](results) | Original single-observer, equilibrium, StarSystem and website comparison results |

The finite solutions apply under the stated simulator and graph assumptions. The broader Omni-Intelligence objective and the proposal’s open mathematical conjectures remain unresolved.
