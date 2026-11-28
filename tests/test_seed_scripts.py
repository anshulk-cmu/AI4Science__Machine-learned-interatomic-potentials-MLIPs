"""The evaluation job scripts read the checkpoint of the chosen seed (seed 0 by default), and cluster_se.py can skip the seed 0 reference check."""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASH = shutil.which("bash")
VARIANTS = ("dense", "dense_scaled", "global_frozen", "global", "element", "local6", "local_global", "local12")


def make_tree(base, runs, seed):
    for v in VARIANTS:
        d = Path(base) / runs / f"long_{v}_s{seed}_400000" / "train" / f"long_{v}_s{seed}_400000" / "checkpoints" / "final"
        d.mkdir(parents=True)
        (d / "inference_ckpt.pt").write_bytes(b"x")


def run_script(script, **env):
    full = dict(os.environ, DRY_RUN="1", **env)
    full["PATH"] = os.pathsep.join([str(Path(BASH).parent), full["PATH"]])      # the same bash as the other shell tests
    return subprocess.run([BASH, (ROOT / "slurm" / script).as_posix()], env=full, capture_output=True, text=True, timeout=60)


@unittest.skipUnless(BASH, "needs bash")
class SeedScriptsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        make_tree(self.tmp.name, "runs", 0)
        make_tree(self.tmp.name, "runs_seeds", 1)
        self.root = Path(self.tmp.name).as_posix()
        self.base = dict(SHARED=self.root, VARIANT="local6", TAG="t", NSHARDS="4", LIST="x")

    def test_eval_rows_default_is_seed_0(self):
        r = run_script("eval_rows.sh", **self.base)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("runs/long_local6_s0_400000", r.stdout.replace("\\", "/"))
        self.assertIn("eval/t/local6_s0of4.csv", r.stdout.replace("\\", "/"))

    def test_eval_rows_seed_1_reads_runs_seeds(self):
        r = run_script("eval_rows.sh", RUNS_DIR=f"{self.root}/runs_seeds", SEED="1", **self.base)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("runs_seeds/long_local6_s1_400000", r.stdout.replace("\\", "/"))

    def test_eval_rows_missing_seed_fails(self):
        r = run_script("eval_rows.sh", SEED="2", **self.base)
        self.assertNotEqual(r.returncode, 0)

    def test_size_consistency_seeds(self):
        r = run_script("size_consistency_final.sh", SHARED=self.root)
        self.assertEqual(r.returncode, 0, r.stderr)
        out = r.stdout.replace("\\", "/")
        self.assertEqual(out.count("/runs/long_"), len(VARIANTS))
        self.assertNotIn("_s1_400000", out)
        self.assertIn("eval/sizecons/dense.txt", out)
        r = run_script("size_consistency_final.sh", SHARED=self.root, RUNS_DIR=f"{self.root}/runs_seeds", SEED="1")
        self.assertEqual(r.returncode, 0, r.stderr)
        out = r.stdout.replace("\\", "/")
        self.assertEqual(out.count("runs_seeds/long_"), len(VARIANTS))
        self.assertIn("eval/sizecons_s1/dense.txt", out)

    def test_size_consistency_variant_list_replaces_the_default(self):
        for v in ("local3", "element_local"):
            d = Path(self.root) / "runs" / f"long_{v}_s0_400000" / "train" / "x" / "checkpoints" / "final"
            d.mkdir(parents=True)
            (d / "inference_ckpt.pt").write_bytes(b"x")
        r = run_script("size_consistency_final.sh", SHARED=self.root, VARIANTS="local3 element_local")
        self.assertEqual(r.returncode, 0, r.stderr)
        out = r.stdout.replace("\\", "/")
        self.assertEqual(out.count("/runs/long_"), 2)
        self.assertIn("eval/sizecons/local3.txt", out)
        self.assertIn("eval/sizecons/element_local.txt", out)

    def test_final_timing_job_times_all_8_checkpoints_of_the_seed(self):
        for seed, extra in ((0, {}), (1, dict(SEED="1", RUNS_DIR=f"{self.root}/runs_seeds"))):
            r = run_script("inference_timing_final.sh", SHARED=self.root, **extra)
            self.assertEqual(r.returncode, 0, r.stderr)
            lines = r.stdout.replace("\\", "/").splitlines()
            ckpts = [lines[i + 1] for i, x in enumerate(lines) if x == "--ckpt"]
            self.assertEqual([c.split(":")[0] for c in ckpts], list(VARIANTS))
            self.assertTrue(all(c.split(":")[1] == str(seed) and f"long_{c.split(':')[0]}_s{seed}_400000/" in c for c in ckpts))
            self.assertIn(f"eval/timing_final_s{seed}_manual/inference_timing_final.csv", lines[-1])
        r = run_script("inference_timing_final.sh", SHARED=self.root, SEED="2")
        self.assertNotEqual(r.returncode, 0)

    def test_cluster_se_has_the_skip_flag(self):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "cluster_se.py"), "tables", "--help"],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("--skip-reference-check", r.stdout)


if __name__ == "__main__":
    unittest.main()
