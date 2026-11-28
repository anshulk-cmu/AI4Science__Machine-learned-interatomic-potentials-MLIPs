"""audit/s66x8.py: parsing the downloaded data as text, the committed data set, the far separation and the tables."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from audit import s66x8  # noqa: E402
from test_molecular_audit import PairPotential  # noqa: E402

GEOMETRY = '''
    units Angstrom
    0 1
    O               -1.4    -0.04     0.004
    H               -1.7     0.85    -0.016
    --
    0 1
    O                1.3     0.03    -0.004
    H                1.7    -0.39     0.76
'''


def psi4_text(geometry=GEOMETRY, drop_bind=False):
    """A text shaped like Psi4's S66by8.py, for 66 systems x 8 factors with one small geometry."""
    lines = ["HB = [str(rxn) + d for rxn in range(1,  24) for d in dist]",
             "DD = [str(rxn) + d for rxn in range(24, 47) for d in dist]",
             "MX = [str(rxn) + d for rxn in range(47, 67) for d in dist]"]
    for s in range(1, 67):
        for i, f in enumerate(s66x8.FACTORS):
            key = f"'{s}-{f}'".ljust(24)
            if not (drop_bind and (s, f) == (5, "1.0")):
                lines.append(f"BIND['%s-%s'            % (dbse, {key})] =   {-(s + i / 10):.3f}")
            lines.append(f"TAGL['%s-%s'            % (dbse, {key})] = \"\"\"System {s} \"\"\"")
            lines.append(f"TAGL['%s-%s-dimer'      % (dbse, {key})] = \"\"\"Dimer from System {s} \"\"\"")
            lines.append(f"GEOS['%s-%s-%s' % (dbse, '{s}-{f}', 'dimer')] = qcdb.Molecule(\"\"\"{geometry}\"\"\")")
    return "\n".join(lines) + "\n"


class ParseTests(unittest.TestCase):
    def test_psi4_text_is_parsed_as_data(self):
        records = s66x8.parse_psi4(psi4_text())
        self.assertEqual(len(records), 528)
        r = records[8 * 4 + 2]                                      # system 5, factor 1.0
        self.assertEqual((r["system"], r["factor"], r["name"], r["reference_kcal_mol"]), (5, "1.0", "System 5", -5.2))
        self.assertEqual(r["fragments"][1], {"charge": 0, "multiplicity": 1, "symbols": ["O", "H"],
                                             "positions": [[1.3, 0.03, -0.004], [1.7, -0.39, 0.76]]})
        self.assertEqual([records[8 * (s - 1)]["interaction_class"] for s in (23, 24, 46, 47, 66)],
                         ["hydrogen bonds", "dispersion", "dispersion", "other (mixed)", "other (mixed)"])

    def test_malformed_input_is_refused(self):
        for text in (psi4_text(drop_bind=True), psi4_text(GEOMETRY.replace("--\n", "")),
                     psi4_text(GEOMETRY.replace("    0 1\n    O                1.3", "    1 2\n    O                1.3")),
                     psi4_text(GEOMETRY.replace("units Angstrom", "units Bohr")),
                     psi4_text().replace("range(47, 67)", "range(46, 67)")):
            with self.assertRaises(ValueError):
                s66x8.parse_psi4(text)

    def test_begdb_rows(self):
        page = ("<tr><td>01 Water ... Water (0.90)</td><td>MP2/cc-pVTZ CP</td><td>-4.57</td></tr>"
                "<tr><td>66 MeNH2 ...  Pyridine (2.00)</td><td>MP2/cc-pVTZ CP</td><td>-0.49</td></tr>"
                "<tr><td>system name</td><td>optimization level</td><td>CCSD(T)</td></tr>")
        self.assertEqual(s66x8.parse_begdb(page), {(1, "0.9"): -4.57, (66, "2.0"): -0.49})


class CommittedDataTests(unittest.TestCase):
    """The data set in audit/s66x8/: counts, classes and reference values checked against the BEGDB table."""

    @classmethod
    def setUpClass(cls):
        cls.meta, cls.dimers = s66x8.load_dimers()

    def test_counts_classes_and_charges(self):
        self.assertEqual(len(self.dimers), 528)
        self.assertEqual(len({d["system"] for d in self.dimers}), 66)
        for f in s66x8.FACTORS:
            self.assertEqual(sum(d["factor"] == f for d in self.dimers), 66)
        self.assertEqual({c: sum(d["interaction_class"] == c for d in self.dimers) // 8 for c, _, _ in s66x8.CLASSES},
                         {"hydrogen bonds": 23, "dispersion": 23, "other (mixed)": 20})
        self.assertTrue(all(f["charge"] == 0 and f["multiplicity"] == 1 for d in self.dimers for f in d["fragments"]))
        self.assertEqual(self.meta["begdb_check"]["max_abs_difference_kcal_mol"], 0.0)
        self.assertLess(self.meta["begdb_geometry_check"]["max_abs_distance_difference_A"], 1e-5)

    def test_reference_values(self):
        # BEGDB S66x8 table, CCSD(T)/CBS (kcal/mol), read on 2026-11-28
        get = {(d["system"], d["factor"]): d for d in self.dimers}
        for key, value, name in (((1, "0.9"), -4.57, "Water ... Water"), ((1, "1.0"), -4.89, "Water ... Water"),
                                 ((24, "1.0"), -2.74, "Benzene ...  Benzene (pi-pi)"), ((66, "2.0"), -0.49, "MeNH2 ...  Pyridine")):
            self.assertEqual((get[key]["reference_kcal_mol"], get[key]["name"]), (value, name))
        # every complex binds at the equilibrium distance and is weaker at 2.0 times it (benzene-ethene, system 30,
        # is +0.01 kcal/mol at 2.0 in both sources)
        for s in range(1, 67):
            curve = [get[s, f]["reference_kcal_mol"] for f in s66x8.FACTORS]
            self.assertLess(curve[2], 0, s)
            self.assertGreater(curve[-1], min(curve), s)


class GeometryTests(unittest.TestCase):
    def test_far_separation_is_rigid_and_above_the_threshold(self):
        _, dimers = s66x8.load_dimers()
        for d in dimers[::37]:
            s = s66x8.structures(d)
            a, b, b_far = s["A"].positions, s["B"].positions, s["B_far"].positions
            self.assertGreaterEqual(s66x8.min_distance(a, b_far), s66x8.FAR_A)
            self.assertLess(s66x8.min_distance(a, b_far), s66x8.FAR_A + 1e-3)
            shift = b_far - b
            np.testing.assert_allclose(shift, np.broadcast_to(shift[0], shift.shape), atol=1e-12)
            np.testing.assert_array_equal(s["AB_far"].positions[: len(a)], a)
            self.assertTrue(all(not x.pbc.any() and x.info == {"charge": 0, "spin": 1} for x in s.values()))
            self.assertEqual(len({tuple(np.round(x.cell.lengths(), 9)) for x in s.values()}), 1)


class EvaluateTests(unittest.TestCase):
    def test_a_local_model_gives_zero_far_and_the_tables_add_up(self):
        _, dimers = s66x8.load_dimers()
        part = [d for d in dimers if d["system"] in (1, 30, 50)]
        local, nonlocal_ = PairPotential(), PairPotential(global_scale=True)
        rows = s66x8.evaluate(local, part, "local") + s66x8.evaluate(nonlocal_, part, "global-like")
        mev = s66x8.kcal_to_mev()
        self.assertAlmostEqual(mev, 43.364, delta=1e-3)
        for r in rows:
            self.assertAlmostEqual(r["predicted_kcal_mol"] * mev / 1000, r["E_AB_eV"] - r["E_A_eV"] - r["E_B_eV"], places=12)
            self.assertAlmostEqual(r["error_meV"], (r["predicted_kcal_mol"] - r["reference_kcal_mol"]) * mev, places=9)
        self.assertTrue(all(abs(r["far_E_int_meV"]) < 1e-9 for r in rows if r["model"] == "local"))
        self.assertTrue(any(abs(r["far_E_int_meV"]) > 1 for r in rows if r["model"] == "global-like"))
        summary = s66x8.summarize(rows)
        by = {(r["model"], r["group_type"], r["group"]): r for r in summary}
        mine = [r for r in rows if r["model"] == "local"]
        self.assertAlmostEqual(by["local", "all", "all"]["mae_kcal_mol"], np.mean([abs(r["error_kcal_mol"]) for r in mine]))
        self.assertEqual(by["local", "factor", "1.25"]["n"], 3)
        self.assertEqual((by["local", "class", "dispersion"]["n"], by["local", "class", "other (mixed)"]["n"]), (8, 8))
        self.assertAlmostEqual(np.mean([by["local", "factor", f]["mae_kcal_mol"] for f in s66x8.FACTORS]),
                               by["local", "all", "all"]["mae_kcal_mol"])
        text = s66x8.markdown(summary, {"source": "x", "sha256": "0" * 64}, "t", [("local", "p")])
        self.assertIn("CCSD(T)/CBS", text)
        self.assertIn("wB97M-V", text)
        with tempfile.TemporaryDirectory() as tmp:
            s66x8.write_csv(Path(tmp) / "x.csv", rows)
            self.assertEqual(len((Path(tmp) / "x.csv").read_text(encoding="utf-8").splitlines()), len(rows) + 1)


if __name__ == "__main__":
    unittest.main()
