# Seed 1 of the 8 long runs (400,000 steps), and S66x8

Evaluated 21 to 28 November 2026 with the scripts of `docs/final-evaluation.md` (`SEED=1`, `RUNS_DIR=runs_seeds`). All
segments of all 8 seed 1 runs ran the same code (sha256 `74d57c6e`, commit `cdb792b` and later).

## Test set (399,276 structures), force MAE in meV per angstrom

| Model | seed 0 | seed 1 |
|---|---:|---:|
| Element | 26.07 | 26.06 |
| Local-6 | 27.19 | 26.97 |
| Local-12 | 27.26 | 27.04 |
| Global | 27.18 | 27.07 |
| Local+Global | 27.51 | 27.23 |
| Frozen | 27.72 | 27.77 |
| Scaled Dense | 27.92 | 27.77 |
| Dense | 28.65 | 28.79 |

Local-6 minus Global: +0.007 (seed 0), -0.097 (seed 1). Element minus Local-6: -1.116, -0.908.

## Size consistency, Al and Ni slabs, 21 geometries, gap 100 angstrom (mean, meV)

| Model | seed 0 | seed 1 |
|---|---:|---:|
| Global | -63,711 | -808,811 |
| Local+Global | -9,577 | +2,425 |
| Element, Local-6, Local-12, Dense, Scaled Dense, Frozen | below 4e-6 | below 4e-6 |

Local-12 is not additive at 8 and 10 angstrom in both seeds. The seed 1 value of Global at 8 angstrom (ideal
geometry) was recomputed on a second machine: -811,140 meV; Al+Al and Ni+Ni controls give 0. The size of the Global
error is not stable across seeds (the slabs are far from the training data); that it is nonzero and flat in distance is.
Along training (every 10,000 steps) the seed 1 error of Global lies between 0.8 and 837 eV from step 40,000 on.

## S66x8 interaction energies

`results/s66x8_s0.md` and `results/s66x8_s1.md`. Mean absolute error against CCSD(T)/CBS: 0.12 to 0.17 kcal/mol for all
models; no ranking holds in both seeds. For pairs moved to 12.5 angstrom, models without a whole-structure input give
zero; Global gives up to 9.9 meV (seed 0) and 25.4 meV (seed 1), Local+Global up to 21.7 and 18 meV.

## Files

`results/seed1/`: composition cluster-SE tables (`final_test_*cluster*.csv`, by size), validation list, size check,
curves, and the Global size check along training.
