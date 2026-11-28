"""S66x8 interaction energies of trained checkpoints: E_int = E(AB) - E(A) - E(B), monomers in the dimer geometry.

The 528 dimers of Rezac, Riley and Hobza (JCTC 7, 2427, 2011): 66 complexes at 8 separations (0.90 to 2.00 times the
equilibrium distance), reference CCSD(T)/CBS interaction energies in kcal/mol. Data and provenance: audit/s66x8/.
Each dimer is also evaluated far apart: monomer B moved rigidly along the line between the monomer centroids until the
closest A-B distance is FAR_A (12.5 A), where a size-consistent model must give E_int = 0.

The reference level (CCSD(T)/CBS) is not the training level (OMol25: wB97M-V/def2-TZVPD), so the errors mix the model
error with the difference between the two levels.

  prepare: python audit/s66x8.py prepare --psi4 S66by8.py.txt --begdb begdb_s66x8.html --begdb-xyz s66x8_begdb.zip
  run:     python audit/s66x8.py run --runs-dir finalRuns --seed 0 --tag s0
           python audit/s66x8.py run --ckpt local6=PATH [--ckpt ...] --tag mine
The downloaded files are parsed as text with regular expressions; they are never imported or executed.
"""
import argparse
import csv
import hashlib
import html
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "audit" / "s66x8" / "s66x8.json"
FACTORS = ("0.9", "0.95", "1.0", "1.05", "1.1", "1.25", "1.5", "2.0")
CLASSES = (("hydrogen bonds", 1, 23), ("dispersion", 24, 46), ("other (mixed)", 47, 66))     # Table 2 of the paper
FAR_A = 12.5
VARIANTS = ("dense", "dense_scaled", "global_frozen", "global", "element", "local6", "local_global", "local12")


def kcal_to_mev():
    from ase import units
    return 1000 * units.kcal / units.mol


def interaction_class(system):
    return next(name for name, lo, hi in CLASSES if lo <= system <= hi)


# ---------- prepare: parse the Psi4 database text (as data) and check it against BEGDB ----------

def parse_geometry(block):
    """Two neutral singlet fragments from a Psi4 molecule string: 'units Angstrom', then '0 1' and atom lines per
    fragment, fragments separated by '--'."""
    lines = [x.strip() for x in block.strip().splitlines() if x.strip()]
    if not lines or lines[0].lower() != "units angstrom":
        raise ValueError("geometry must start with 'units Angstrom'")
    fragments, current = [], None
    for line in lines[1:]:
        if line == "--":
            current = None
            continue
        parts = line.split()
        if current is None:
            if parts != ["0", "1"]:
                raise ValueError(f"fragment must start with charge 0 and multiplicity 1, got {line!r}")
            current = {"charge": 0, "multiplicity": 1, "symbols": [], "positions": []}
            fragments.append(current)
            continue
        if len(parts) != 4 or not re.fullmatch(r"[A-Z][a-z]?", parts[0]):
            raise ValueError(f"bad atom line {line!r}")
        xyz = [float(v) for v in parts[1:]]
        if not all(math.isfinite(v) for v in xyz):
            raise ValueError(f"non-finite coordinate in {line!r}")
        current["symbols"].append(parts[0])
        current["positions"].append(xyz)
    if len(fragments) != 2 or not all(f["symbols"] for f in fragments):
        raise ValueError("expected two nonempty fragments")
    return fragments


KEY = r"'(\d+)-(\d+(?:\.\d+)?)'"


def parse_psi4(text):
    """[{system, factor, name, class, reference_kcal_mol, fragments}] from the text of Psi4's S66by8.py."""
    for name, lo, hi in (("HB", 1, 24), ("DD", 24, 47), ("MX", 47, 67)):
        if not re.search(rf"^{name} = \[str\(rxn\) \+ d for rxn in range\({lo},\s*{hi}\) for d in dist\]", text, re.M):
            raise ValueError(f"the {name} subset is not systems {lo} to {hi - 1}")
    bind = {(int(s), f): float(v) for s, f, v in
            re.findall(rf"^BIND\['%s-%s'\s+% \(dbse, {KEY}\s*\)\] =\s*(-?\d+\.\d+)\s*$", text, re.M)}
    names = {(int(s), f): v.strip() for s, f, v in re.findall(rf"^TAGL\['%s-%s'\s+% \(dbse, {KEY}\s*\)\] = \"\"\"(.*?)\"\"\"", text, re.M)}
    geos = re.findall(rf"^GEOS\['%s-%s-%s' % \(dbse, {KEY}, 'dimer'\)\] = qcdb\.Molecule\(\"\"\"(.*?)\"\"\"\)", text, re.M | re.S)
    keys = [(s, f) for s in range(1, 67) for f in FACTORS]
    if len(geos) != len(keys) or sorted(bind) != sorted(keys) or sorted(names) != sorted(keys):
        raise ValueError(f"expected 528 geometries, references and names; got {len(geos)}, {len(bind)}, {len(names)}")
    records = []
    for s, f, block in geos:
        key = (int(s), f)
        records.append(dict(system=key[0], factor=f, name=names[key], interaction_class=interaction_class(key[0]),
                            reference_kcal_mol=bind[key], fragments=parse_geometry(block)))
    records.sort(key=lambda r: (r["system"], FACTORS.index(r["factor"])))
    if [(r["system"], r["factor"]) for r in records] != keys:
        raise ValueError("duplicate or missing dimers")
    return records


def parse_begdb(text):
    """{(system, factor): CCSD(T)/CBS kcal/mol} from the BEGDB S66x8 table page, rows like '01 Water ... Water (0.90)'."""
    out = {}
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", text, re.S):
        cells = [html.unescape(re.sub(r"<[^>]+>", "", c)).strip() for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, re.S)]
        m = re.fullmatch(r"(\d\d) .+ \((\d\.\d\d)\)", cells[0]) if cells else None
        if m and len(cells) >= 3 and re.fullmatch(r"-?\d+(\.\d+)?", cells[2]):
            out[int(m.group(1)), str(float(m.group(2)))] = float(cells[2])       # 0.90 -> 0.9, as in Psi4
    return out


def begdb_geometry_difference(zip_path, records):
    """Largest difference (A) of any interatomic distance between the Psi4 dimers and the BEGDB xyz files, read from
    the zip in memory (never extracted). The files are 'NNNN_SSName' plus the factor times 100, for example
    2699_01WaterWater090.xyz; the two sources use different origins, so distances are compared, not coordinates."""
    import zipfile
    by_key = {(r["system"], r["factor"]): r for r in records}
    worst, seen = 0.0, set()
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            m = re.fullmatch(r"\d+_(\d\d)\w*?(\d)(\d\d)\.xyz", name)
            if not m:
                raise ValueError(f"unexpected file {name!r} in the BEGDB archive")
            key = (int(m.group(1)), str(float(f"{m.group(2)}.{m.group(3)}")))
            lines = z.read(name).decode("ascii").splitlines()
            n = int(lines[0])
            atoms = [x.split() for x in lines[2:2 + n]]
            r = by_key[key]
            symbols = r["fragments"][0]["symbols"] + r["fragments"][1]["symbols"]
            if [x[0] for x in atoms] != symbols:
                raise ValueError(f"{name}: atoms differ from the Psi4 dimer {key}")
            ours = np.array(r["fragments"][0]["positions"] + r["fragments"][1]["positions"])
            theirs = np.array([[float(v) for v in x[1:4]] for x in atoms])
            dist = lambda p: np.linalg.norm(p[:, None] - p[None], axis=-1)
            worst = max(worst, float(np.abs(dist(ours) - dist(theirs)).max()))
            seen.add(key)
    if seen != set(by_key):
        raise ValueError(f"BEGDB archive covers {len(seen)} of the 528 dimers")
    return worst


def prepare(a):
    raw = Path(a.psi4).read_bytes()
    records = parse_psi4(raw.decode("utf-8"))
    meta = dict(source="Psi4 database S66by8.py (Rezac, Riley, Hobza, J. Chem. Theory Comput. 7, 2427, 2011)",
                url=a.url, sha256=hashlib.sha256(raw).hexdigest(), units="angstrom, kcal/mol",
                reference_level="CCSD(T)/CBS (the original S66x8 benchmark values)")
    if a.begdb:
        begdb = parse_begdb(Path(a.begdb).read_text(encoding="utf-8", errors="replace"))
        keys = [(r["system"], r["factor"]) for r in records]
        if sorted(begdb) != sorted(keys):
            raise ValueError(f"BEGDB table has {len(begdb)} rows, not the 528 dimers")
        diff = max(abs(begdb[r["system"], r["factor"]] - r["reference_kcal_mol"]) for r in records)
        meta["begdb_check"] = dict(url=a.begdb_url, rows=len(begdb), max_abs_difference_kcal_mol=round(diff, 6))
        print(f"BEGDB: {len(begdb)} rows, largest difference to Psi4 {diff:.6f} kcal/mol")
    if a.begdb_xyz:
        worst = begdb_geometry_difference(a.begdb_xyz, records)
        meta["begdb_geometry_check"] = dict(url=a.begdb_xyz_url, files=528, max_abs_distance_difference_A=worst)
        print(f"BEGDB geometries: 528 files, largest interatomic distance difference {worst:.3g} A")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(meta=meta, dimers=records), separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"wrote {len(records)} dimers of {len({r['system'] for r in records})} systems to {a.out}")


# ---------- run: energies of the checkpoints ----------

def load_dimers(path=DATA):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    dimers = data["dimers"]
    if len(dimers) != 528 or {(d["system"], d["factor"]) for d in dimers} != {(s, f) for s in range(1, 67) for f in FACTORS}:
        raise ValueError(f"{path} does not hold the 528 S66x8 dimers")
    return data["meta"], dimers


def min_distance(a, b):
    return float(np.linalg.norm(a[:, None] - b[None], axis=-1).min())


def far_apart(pos_a, pos_b, far=FAR_A):
    """Positions of B moved rigidly along the centroid line until the closest A-B distance is at least far."""
    direction = pos_b.mean(0) - pos_a.mean(0)
    direction /= np.linalg.norm(direction)
    moved = pos_b.copy()
    for _ in range(10000):
        d = min_distance(pos_a, moved)
        if d >= far:
            return moved
        moved += (far - d + 1e-6) * direction       # changes every A-B distance by at most this step
    raise RuntimeError("far separation did not converge")


def structures(dimer, far=FAR_A):
    """ase Atoms A, B, AB, B far and AB far: neutral singlets, not periodic, all in one cell so that only positions differ."""
    from ase import Atoms
    fa, fb = dimer["fragments"]
    pa, pb = np.array(fa["positions"]), np.array(fb["positions"])
    pb_far = far_apart(pa, pb, far)
    out = dict(A=Atoms(fa["symbols"], pa), B=Atoms(fb["symbols"], pb), B_far=Atoms(fb["symbols"], pb_far))
    out["AB"] = Atoms(fa["symbols"] + fb["symbols"], np.vstack((pa, pb)))
    out["AB_far"] = Atoms(fa["symbols"] + fb["symbols"], np.vstack((pa, pb_far)))
    cell = np.diag(np.ptp(out["AB_far"].positions, axis=0) + 40)
    for atoms in out.values():
        atoms.set_cell(cell)
        atoms.pbc = False
        atoms.info.update(charge=0, spin=1)
    return out


def evaluate(energy, dimers, label, far=FAR_A):
    """One row per dimer: predicted and reference E_int and the far-apart E_int of one model (energy(atoms) in eV)."""
    mev = kcal_to_mev()
    rows = []
    for d in dimers:
        s = structures(d, far)
        e = {k: energy(v) for k, v in s.items()}
        e_int = e["AB"] - e["A"] - e["B"]
        e_far = e["AB_far"] - e["A"] - e["B_far"]
        ref = d["reference_kcal_mol"]
        pred = 1000 * e_int / mev
        rows.append(dict(model=label, system=d["system"], factor=d["factor"], name=d["name"],
                         interaction_class=d["interaction_class"], atoms_a=len(s["A"]), atoms_b=len(s["B"]),
                         reference_kcal_mol=ref, predicted_kcal_mol=pred, error_kcal_mol=pred - ref,
                         error_meV=(pred - ref) * mev, far_min_distance_A=min_distance(s["A"].positions, s["B_far"].positions),
                         far_E_int_meV=1000 * e_far, E_AB_eV=e["AB"], E_A_eV=e["A"], E_B_eV=e["B"],
                         E_AB_far_eV=e["AB_far"], E_B_far_eV=e["B_far"]))
    return rows


def summarize(rows):
    """MAE and mean signed error in kcal/mol and meV per model: all dimers, per distance factor, per class; and the
    largest and mean |E_int| of the far-apart dimers."""
    mev = kcal_to_mev()
    out = []
    for model in dict.fromkeys(r["model"] for r in rows):
        mine = [r for r in rows if r["model"] == model]
        far = np.array([abs(r["far_E_int_meV"]) for r in mine])
        groups = [("all", "all", mine)]
        groups += [("factor", f, [r for r in mine if r["factor"] == f]) for f in FACTORS]
        groups += [("class", c, [r for r in mine if r["interaction_class"] == c]) for c, _, _ in CLASSES]
        for kind, group, part in groups:
            err = np.array([r["error_kcal_mol"] for r in part])
            out.append(dict(model=model, group_type=kind, group=group, n=len(part), mae_kcal_mol=np.abs(err).mean(),
                            mae_meV=np.abs(err).mean() * mev, mse_kcal_mol=err.mean(), mse_meV=err.mean() * mev,
                            far_max_abs_meV=far.max() if kind == "all" else "", far_mean_abs_meV=far.mean() if kind == "all" else ""))
    return out


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {path}")


CAVEAT = ("The reference interaction energies are CCSD(T)/CBS (Rezac, Riley and Hobza 2011); the models were trained on "
          "OMol25 energies at the wB97M-V/def2-TZVPD level. The errors therefore include the difference between the two "
          "levels of theory, not only the error of the model, and are not a test on the training distribution.")


def markdown(summary, meta, tag, checkpoints):
    lines = [f"# S66x8 interaction energies, {tag}", "", f"**Comparison level.** {CAVEAT}", "",
             f"Data: {meta['source']}, sha256 {meta['sha256'][:16]}. Charge 0, spin multiplicity 1, task omol, float64. "
             f"E_int = E(AB) - E(A) - E(B) with the monomers in the dimer geometry (no relaxation, no counterpoise). "
             f"Far: monomer B moved along the centroid line to a closest A-B distance of {FAR_A} A; a size-consistent "
             "model gives 0 there.", "", "Checkpoints:", ""]
    lines += [f"- {m}: `{p}`" for m, p in checkpoints]
    models = list(dict.fromkeys(r["model"] for r in summary))
    get = {(r["model"], r["group_type"], r["group"]): r for r in summary}
    for title, kind, groups in (("Mean absolute error, all 528 dimers", "all", ["all"]),
                                ("Mean absolute error (kcal/mol) by distance factor", "factor", list(FACTORS)),
                                ("Mean absolute error (kcal/mol) by interaction class", "class", [c for c, _, _ in CLASSES])):
        lines += ["", f"## {title}", ""]
        if kind == "all":
            lines += ["| Model | MAE (kcal/mol) | MAE (meV) | Mean signed error (kcal/mol) | Far: max abs E_int (meV) | Far: mean abs E_int (meV) |",
                      "|---|---:|---:|---:|---:|---:|"]
            for m in models:
                r = get[m, "all", "all"]
                lines.append(f"| {m} | {r['mae_kcal_mol']:.3f} | {r['mae_meV']:.1f} | {r['mse_kcal_mol']:+.3f} | "
                             f"{r['far_max_abs_meV']:.3g} | {r['far_mean_abs_meV']:.3g} |")
        else:
            lines += ["| Model | " + " | ".join(groups) + " |", "|---|" + "---:|" * len(groups)]
            for m in models:
                lines.append(f"| {m} | " + " | ".join(f"{get[m, kind, g]['mae_kcal_mol']:.3f}" for g in groups) + " |")
    return "\n".join(lines) + "\n"


def checkpoint_list(a):
    if a.ckpt:
        return [tuple(c.split("=", 1)) for c in a.ckpt]
    out = []
    for v in VARIANTS:
        found = sorted(Path(a.runs_dir).glob(f"long_{v}_s{a.seed}_400000/train/*/checkpoints/final/inference_ckpt.pt"))
        if len(found) != 1:
            raise SystemExit(f"expected one final checkpoint for {v} seed {a.seed}, found {found}")
        out.append((v, found[0].as_posix()))
    return out


def run(a):
    sys.path.insert(0, str(ROOT / "audit"))
    import models
    meta, dimers = load_dimers(a.data)
    if a.limit:
        dimers = dimers[: a.limit]
    checkpoints = checkpoint_list(a)
    rows = []
    for label, path in checkpoints:
        energy, _ = models.load("uma", path, "omol", "float64")
        part = evaluate(energy, dimers, label, a.far)
        rows += part
        mae = np.mean([abs(r["error_kcal_mol"]) for r in part])
        print(f"{label}: MAE {mae:.3f} kcal/mol over {len(part)} dimers; far max |E_int| "
              f"{max(abs(r['far_E_int_meV']) for r in part):.3g} meV", flush=True)
        del energy
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / f"s66x8_{a.tag}_dimers.csv", rows)
    summary = summarize(rows)
    write_csv(out / f"s66x8_{a.tag}_summary.csv", summary)
    (out / f"s66x8_{a.tag}.md").write_text(markdown(summary, meta, a.tag, checkpoints), encoding="utf-8")
    print(CAVEAT)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--psi4", required=True, help="downloaded text of psi4/share/psi4/databases/S66by8.py")
    p.add_argument("--url", default="https://raw.githubusercontent.com/psi4/psi4/aa0f3f839a19a84f8ddb1a5ad4937191984faa28/"
                                    "psi4/share/psi4/databases/S66by8.py")
    p.add_argument("--begdb", help="saved BEGDB S66x8 table page, to check every reference value")
    p.add_argument("--begdb-url", default="http://www.begdb.org/index.php?action=oneDataset&id=26&state=show&order=ASC&by=name_m&method=")
    p.add_argument("--begdb-xyz", help="saved BEGDB S66x8 structure archive (zip), to check every geometry")
    p.add_argument("--begdb-xyz-url", default="http://www.begdb.org/moldown.php?id=26")
    p.add_argument("--out", default=str(DATA))
    p.set_defaults(fn=prepare)
    p = sub.add_parser("run")
    p.add_argument("--ckpt", action="append", help="LABEL=PATH (repeatable); default: the 8 final checkpoints in --runs-dir")
    p.add_argument("--runs-dir", default=str(ROOT / "finalRuns"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", required=True, help="names the outputs: results/s66x8_<tag>_*.csv and .md")
    p.add_argument("--out-dir", default=str(ROOT / "results"))
    p.add_argument("--data", default=str(DATA))
    p.add_argument("--far", type=float, default=FAR_A)
    p.add_argument("--limit", type=int, default=0, help="first N dimers only (a quick check)")
    p.set_defaults(fn=run)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
