# S66x8 data

`s66x8.json` holds the 528 dimers of S66x8 (66 complexes, each at 8 separations: 0.90, 0.95, 1.00, 1.05, 1.10, 1.25, 1.50
and 2.00 times the equilibrium distance) with their reference interaction energies. It is read by `audit/s66x8.py`.

## Source

- Original data: J. Řezáč, K. E. Riley, P. Hobza, "S66: A Well-balanced Database of Benchmark Interaction Energies
  Relevant to Biomolecular Structures", J. Chem. Theory Comput. 7, 2427 to 2438 (2011), doi 10.1021/ct2002946
  (author manuscript: PMC3152974). Reference interaction energies: CCSD(T)/CBS, kcal/mol, the original 2011 values
  (not the later revisions of Brauer et al. 2016 or Kesharwani et al. 2022).
- File parsed: the Psi4 database `S66by8.py`, pinned to the last commit that changed it,
  <https://raw.githubusercontent.com/psi4/psi4/aa0f3f839a19a84f8ddb1a5ad4937191984faa28/psi4/share/psi4/databases/S66by8.py>
  (commit `aa0f3f839a19a84f8ddb1a5ad4937191984faa28`, 2026-06-18; master was `c31202fd` on 2026-11-28), 1,205,012 bytes,
  sha256 `323ed2a03d8dd381574ea6e06a848e667daaf1bcb4aec4a1f0d5badaf3aae755`. Its docstring says: "Geometries and
  reference interaction energies from Rezac et al. JCTC 7 2427 (2011)."
- Second source, used only to check: BEGDB (Benchmark Energy & Geometry Database, run by IOCB Prague), data set 26,
  "S66x8: Dissociation curves for the S66 dataset", table page
  <http://www.begdb.org/index.php?action=oneDataset&id=26&state=show&order=ASC&by=name_m&method=> (column CCSD(T)/CBS CP,
  read 2026-11-28, page sha256 `125c813cca270524`) and structure archive <http://www.begdb.org/moldown.php?id=26>
  (528 xyz files, sha256 `a01974c12ea34322`).

## Licence

- The Psi4 file is part of Psi4, GNU Lesser General Public License version 3 (header of the file).
- BEGDB terms (<http://www.begdb.org/index.php?action=license>, read 2026-11-28): "The data contained in the BEGDB
  database were released by their authors free of all copyright restrictions and made fully and freely available to the
  public. The data can be redistributed only with full reference to their source (the original work where data were
  published)." Cite Řezáč, Riley and Hobza (2011) for any use of these numbers.

## How the file was made, and the checks

The downloaded files were treated as untrusted: kept outside the repository, never imported or executed, and read as
text with regular expressions (`audit/s66x8.py prepare`, which refuses any geometry that is not two neutral singlet
fragments in angstrom, and any missing dimer, name or reference value).

```bash
python audit/s66x8.py prepare --psi4 S66by8.py.txt --begdb begdb_s66x8.html --begdb-xyz s66x8_begdb.zip
```

Measured on 2026-11-28 (also stored in the `meta` field of the JSON, and checked by `tests/test_s66x8.py`):

- 528 dimers, 66 complexes, 66 dimers at each of the 8 factors. Classes as in Table 2 of the paper: hydrogen bonds
  1 to 23, dispersion 24 to 46, other (mixed) 47 to 66 (23, 23 and 20 complexes; Psi4's subsets HB, DD and MX are the
  same ranges). Every fragment has charge 0 and multiplicity 1.
- Reference values: all 528 equal the BEGDB CCSD(T)/CBS column (largest difference 0.000 kcal/mol). Examples:
  water dimer -4.57 (0.90), -4.89 (1.00); benzene dimer pi-pi -2.74 (1.00); methylamine-pyridine -0.49 (2.00).
- Geometries: every interatomic distance of all 528 dimers equals the BEGDB xyz files within 1.4e-6 A (the two sources
  use different origins, so distances are compared). The atom order is the same.
- The 1.00 points are not the S66 equilibrium geometries (Psi4's docstring says so), so their values differ slightly from
  Table 2 of the paper: water dimer -4.89 here against -4.92 there, benzene pi-pi -2.74 against -2.82, benzene T-shaped
  transition state (47) -2.87 against -2.88.

## Comparison level

The models of this repository were trained on OMol25 (wB97M-V/def2-TZVPD). The references here are CCSD(T)/CBS, so an
error against them contains the difference between the two levels of theory, not only the error of the model.
