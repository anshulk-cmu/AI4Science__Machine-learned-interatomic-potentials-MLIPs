"""The long-run chain (slurm/long_run.sh, slurm/submit_chain.sh) and the Wave 1 job files, with stand-in commands.

Stand-ins replace python, nvidia-smi, sbatch and squeue, so these tests need bash and nothing else (no GPU, no Slurm).
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import check_pilot_data  # noqa: E402
import collect_final_metrics as cm  # noqa: E402
sys.path.insert(0, str(ROOT))
from training.checkpoints import discover  # noqa: E402

BASH = shutil.which("bash")
VARIANTS = ("dense", "global", "local6", "local12", "element", "local_global", "global_frozen", "dense_scaled")
NEW_VARIANTS = ("local3", "element_local")      # long runs only: no pilot or Wave 1 job
GPU_MIB = {"v100-32": 32768, "l40s-48": 46068, "h100-80": 81559}      # nvidia-smi memory.total on Bridges-2 (pilot summaries)
# smallest nvidia-smi memory.total in each Babel feature class (L40S and H100 measured on Bridges-2, the others product sizes)
FEATURE_MIB = {"VRAM_40GB": 40960, "VRAM_48GB": 46068, "VRAM_80GB": 81559, "VRAM_96GB": 97887, "VRAM_141GB": 143771}
FEAT_40 = "VRAM_40GB|VRAM_48GB|VRAM_80GB|VRAM_96GB|VRAM_141GB"
FEAT_48 = "VRAM_48GB|VRAM_80GB|VRAM_96GB|VRAM_141GB"
FEAT_80 = "VRAM_80GB|VRAM_96GB|VRAM_141GB"
BABEL = ("-A bapoczos -p preempt --qos=preempt_qos -N 1 --gres=gpu:{ranks} --constraint={feat} --cpus-per-gpu=4 --mem-per-gpu=32G "
         "--requeue --signal=B:USR1@90 --open-mode=append -t 47:00:00 --job-name={name} --output={shared}/logs/slurm-%x-%j.out "
         "--mail-type=BEGIN,END,FAIL --mail-user=anshulk@andrew.cmu.edu ")

FAKE_PY = r"""#!/bin/bash
echo "$*" >> "$STUB_CALLS"
[ -n "${STUB_ENV:-}" ] && echo "PYTHONUNBUFFERED=${PYTHONUNBUFFERED:-unset} $3 $4" >> "$STUB_ENV"
shift 2
case "$1" in
    scripts/check_pilot_data.py) [ -n "${STUB_VERIFY_TERM:-}" ] && kill -TERM 0
        echo "PASS  stub list"; echo "RESULT: all checks passed"; exit ${STUB_VERIFY_RC:-0} ;;
    audit/check_checkpoint.py) echo "$2  Delta meV  8 A: 0 [disconnected]"; exit ${STUB_SIZE_RC:-0} ;;
    scripts/check_frozen_router.py) echo "PASS  router frozen"; exit 0 ;;
    -m) [ -n "${STUB_CLOBBER:-}" ] && : > "$STUB_CLOBBER" ;;      # the script file is replaced while training runs
    *) echo "unexpected call $*"; exit 9 ;;
esac
for a in "$@"; do
    case "$a" in +job.timestamp_id=*) NAME=${a#*=} ;; training.steps=*) STEPS=${a#*=} ;; training.ckpt_every=*) CKPT=${a#*=} ;; esac
done
D=$OMOL_RUN_DIR/$NAME
C=$D/checkpoints
[ -e "$D/.distributed-shared-file" ] && echo "stale store file present" >> "$STUB_CALLS"
W=$D/logs/wandb/offline-run-$(date +%s%N)
mkdir -p "$C" "$W" && touch "$W/run.wandb"
last=$(ls -d "$C"/step_*/.metadata 2>/dev/null | sed -E 's#.*/step_([0-9]+)/.*#\1#' | sort -n | tail -1)
save() { mkdir -p "$C/$1" && touch "$C/$1/inference_ckpt.pt" "$C/$1/.metadata"; }
case "$STUB_TRAIN" in
    crash) echo "Traceback: stub crash"; exit 3 ;;
    nccl) save step_0; save step_$(( ${last:-0} + CKPT )); echo "[rank0]:[E1109] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=1)"; exit 1 ;;
    noprogress) exec sleep 60 ;;
    oom) save step_0; save step_$(( ${last:-0} + CKPT )); kill -KILL $$ ;;
    latekill) save step_0; save step_$(( ${last:-0} + CKPT )); sleep 2; kill -KILL $$ ;;
    killjob) save step_0; save step_$(( ${last:-0} + CKPT )); kill -KILL 0 ;;
    # preempt: Slurm sends TERM to every process of the job; usr1: scancel -s USR1 --batch reaches the batch script only
    # (the parent of timeout). fairchem exits 1 on its own SIGTERM path.
    preempt|usr1) save step_0; save step_$(( ${last:-0} + CKPT )); trap 'echo "stub got TERM" >> "$STUB_CALLS"; exit 1' TERM
          if [ "$STUB_TRAIN" = preempt ]; then kill -TERM 0; else kill -USR1 "$(awk '{print $4}' /proc/$PPID/stat)"; fi
          sleep 30 & wait $!; exit 5 ;;
    stop) n=$(( ${last:-0} + CKPT )); save step_0; save step_$n
          echo "{'train/loss': 0.2, 'train/step': $(( n - 1 ))}"
          printf 'Finished aggregating metrics: \n  val/omol.val,omol_energy,per_atom_mae: 0.0200\n  val/omol.val,omol_forces,mae: 0.0500\n  val/loss: 0.0800\n'
          echo "{'train/loss': 0.2, 'train/step': $(( n + 2 ))}"
          mkdir -p "$C/preemption_state"; exec sleep 60 ;;
    finish) for (( s=${last:-0}; s<STEPS; s+=CKPT )); do save step_$s; done
            echo "{'train/loss': 0.1, 'train/step': $(( STEPS - 1 ))}"
            printf 'Finished aggregating metrics: \n  val/omol.val,omol_energy,per_atom_mae: 0.0131\n  val/omol.val,omol_forces,mae: 0.0370\n  val/loss: 0.0608\n'
            save final; exit 0 ;;
esac
"""
FAKE_NVIDIA_SMI = """#!/bin/bash
for i in $(seq ${STUB_GPU_COUNT:-1}); do
    case "$*" in *memory.total*) echo "${STUB_GPU_MIB:-81559}" ;; *memory.used*) echo 1000 ;; *) echo "Stub GPU" ;; esac
done
"""
FAKE_SBATCH = """#!/bin/bash
echo "$*" >> "$STUB_CALLS"
case "$*" in *--test-only*) echo "sbatch: Job 1 to start at 2026-11-02T00:00:00 using 1 processors"; exit 0 ;; esac
n=$(( $(cat "$STUB_COUNTER" 2>/dev/null || echo 500) + 1 )); echo $n > "$STUB_COUNTER"; echo "$n"
"""
FAKE_SQUEUE = """#!/bin/bash
echo "${STUB_QUEUED:-}"
"""


def posix(path):
    return Path(path).as_posix()


def min_mib(script):
    """variant -> MIN_MIB from the case statement of a shell script."""
    text = (ROOT / "slurm" / script).read_text(encoding="utf-8")
    out = {}
    for names, value in re.findall(r"([\w|]+)\)\s*MIN_MIB=(\d+)", text):
        out.update({name: int(value) for name in names.split("|")})
    return out


@unittest.skipUnless(BASH, "needs bash")
class ShellCase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.tmp = Path(self.temp.name)
        self.bin = self.tmp / "bin"
        self.bin.mkdir()
        for name, text in (("python", FAKE_PY), ("nvidia-smi", FAKE_NVIDIA_SMI), ("sbatch", FAKE_SBATCH), ("squeue", FAKE_SQUEUE)):
            path = self.bin / name
            path.write_bytes(text.encode("utf-8"))
            path.chmod(0o755)
        self.calls = self.tmp / "calls.txt"
        self.runs = self.tmp / "runs"
        (self.tmp / "shared").mkdir()

    def run_script(self, script, *args, **env):
        base = {k: v for k, v in os.environ.items() if not k.startswith(("LONG_", "STUB_", "SLURM_"))}
        base.update(PATH=os.pathsep.join([str(self.bin), str(Path(BASH).parent), base["PATH"]]),
                    LONG_SHARED=posix(self.tmp / "shared"), LONG_REPO=posix(ROOT), LONG_RUNS_DIR=posix(self.runs),
                    LONG_PY=posix(self.bin / "python"), STUB_CALLS=posix(self.calls), STUB_COUNTER=posix(self.tmp / "n"))
        base.update({k: str(v) for k, v in env.items()})
        # A new session, so a stand-in that kills its process group (as the scheduler does) cannot reach this test process.
        return subprocess.run([BASH, posix(ROOT / "slurm" / script), *map(str, args)], env=base,
                              capture_output=True, text=True, timeout=180, start_new_session=True)

    def calls_text(self):
        return self.calls.read_text(encoding="utf-8") if self.calls.exists() else ""


class LongRunTests(ShellCase):
    SETTINGS = dict(LONG_STEPS=40, LONG_SEED=0, LONG_EVAL_EVERY=40, LONG_CKPT_EVERY=10, LONG_SEGMENT_HOURS=1)

    def segment(self, job, variant="dense", **env):
        return self.run_script("long_run.sh", variant, **{**self.SETTINGS, "SLURM_JOB_ID": job, **env})

    def folder(self, variant="dense"):
        return self.runs / f"long_{variant}_s0_40"

    def test_refuses_to_start_without_each_required_setting(self):
        for missing in self.SETTINGS:
            with self.subTest(missing=missing):
                env = {k: v for k, v in self.SETTINGS.items() if k != missing}
                r = self.run_script("long_run.sh", "dense", **env)
                self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
                self.assertIn(f"set {missing}", r.stdout)
                self.assertFalse(self.runs.exists())
        for bad in (dict(LONG_SEGMENT_HOURS=49), dict(LONG_CKPT_EVERY=41), dict(LONG_STEPS="08"), dict(LONG_SEED=-1)):
            with self.subTest(bad=bad):
                self.assertEqual(self.run_script("long_run.sh", "dense", **{**self.SETTINGS, **bad}).returncode, 2)
        self.assertEqual(self.run_script("long_run.sh", "local24", **self.SETTINGS).returncode, 2)
        self.assertEqual(self.calls_text(), "")

    def test_chain_stops_by_time_resumes_finishes_and_then_exits_at_once(self):
        r = self.segment(101, STUB_TRAIN="stop", LONG_STOP_MARGIN_SEC=3590)
        run = self.folder()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        summary = (run / "summary.txt").read_text(encoding="utf-8")
        self.assertIn("END   train exit 124", summary)
        self.assertIn("RESULT: stopped by time; complete checkpoints up to step 10", summary)
        self.assertFalse((run / "DONE").exists() or (run / "FAILED").exists())
        # Stopped before the planned steps: the readers refuse it unless partial mode is asked for.
        with self.assertRaises(cm.CollectionError):
            cm.collect_run({"path": str(run)}, 40, source="log")
        row, _ = cm.collect_run({"path": str(run)}, 40, source="log", allow_unfinished=True)
        self.assertEqual((row["reached_step"], row["partial"], row["force_mae_eV_per_A"]), (10, True, 0.05))
        with self.assertRaises(ValueError):
            discover(run, 40)
        self.assertEqual([s for s, _ in discover(run, 40, allow_unfinished=True)], [0, 10])
        store = run / "train" / run.name / ".distributed-shared-file"
        store.touch()

        r = self.segment(102, STUB_TRAIN="finish")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertTrue((run / "DONE").exists())
        summary = (run / "summary.txt").read_text(encoding="utf-8")
        self.assertIn("END   train exit 0", summary)
        self.assertTrue(summary.rstrip().endswith("RESULT: all stages passed"))
        calls = self.calls_text()
        self.assertNotIn("stale store file present", calls)
        train = [c for c in calls.splitlines() if "-m training.run" in c]
        self.assertEqual(len(train), 2)
        for c in train:
            for arg in (f"+job.timestamp_id={run.name}", "training.steps=40", "training.ckpt_every=10", "training.eval_every=40",
                        "job.seed=0", "rhv:" + posix(ROOT / "manifests/split_train_70.txt"),
                        "rhv:" + posix(ROOT / "manifests/split_val_monitor_5k.txt"),
                        "val_dataset.dataset_configs.omol.splits.val.src=" + posix(self.tmp / "shared/data/omol25/train_4M"),
                        "val.metadata_path=" + posix(self.tmp / "shared/data/omol25/pilot/train_4M_index.npz")):
                self.assertIn(arg, c)
            self.assertNotIn("max_steps", c)
            self.assertNotIn("split_test", c)
        verify = [c for c in calls.splitlines() if "check_pilot_data.py verify" in c]
        self.assertTrue(all("--samples manifests/split_samples.json --samples manifests/long_samples.json "
                            "--samples manifests/pilot_samples.json" in c for c in verify))
        size = [c for c in calls.splitlines() if "check_checkpoint.py" in c]
        self.assertEqual(len(size), 1)
        self.assertIn("final/inference_ckpt.pt --gaps 8 10 15 25 100", size[0])
        segments = (run / "segments.txt").read_text(encoding="utf-8").splitlines()
        self.assertEqual([s for s in segments if s.startswith("log ")], ["log logs/train_101.log", "log logs/train_102.log"])
        self.assertEqual(len([s for s in segments if s.startswith("wandb ")]), 2)
        settings = (run / "settings.txt").read_text(encoding="utf-8")
        for key in ("variant", "seed", "steps"):
            self.assertEqual(len(re.findall(rf"(?:^|\s){key}=", settings)), 1)
        self.assertRegex(settings, r"split_train_70\.txt sha256 \w{16}, split_val_monitor_5k\.txt sha256 \w{16} from train_4M ")

        before = self.calls_text()
        r = self.segment(103, STUB_TRAIN="crash")
        self.assertEqual(r.returncode, 0)
        self.assertIn("DONE marker present", r.stdout)
        self.assertEqual(self.calls_text(), before)

        # The readers of the results understand this folder.
        row, provenance = cm.collect_run({"path": str(run)}, 40, source="log")
        self.assertEqual((row["variant"], row["seed"], row["force_mae_eV_per_A"]), ("dense", 0, 0.037))
        self.assertTrue(provenance["source"].endswith("train_102.log"))
        self.assertEqual([s for s, _ in discover(run, 40)], [0, 10, 20, 30, 40])

    def test_lists_come_from_variables(self):
        r = self.segment(151, STUB_TRAIN="finish", LONG_TRAIN_LIST=posix(ROOT / "manifests/long_train_1200k.txt"),
                         LONG_VAL_LIST=posix(ROOT / "manifests/pilot_val_5k.txt"), LONG_VAL_SPLIT="val")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        train = [c for c in self.calls_text().splitlines() if "-m training.run" in c][0]
        for arg in ("long_train_1200k.txt", "pilot_val_5k.txt", "splits.val.src=" + posix(self.tmp / "shared/data/omol25/val"),
                    "val.metadata_path=" + posix(self.tmp / "shared/data/omol25/pilot/val_index.npz")):
            self.assertIn(arg, train)
        self.assertNotIn("split_", train)

    def test_crash_writes_failed_and_stops_the_chain(self):
        r = self.segment(201, STUB_TRAIN="crash")
        self.assertEqual(r.returncode, 1)
        self.assertIn("training exited 3", (self.folder() / "FAILED").read_text(encoding="utf-8"))
        n = len(self.calls_text().splitlines())
        r = self.segment(202, STUB_TRAIN="finish")
        self.assertEqual(r.returncode, 1)
        self.assertEqual(len(self.calls_text().splitlines()), n)

    def test_an_nccl_timeout_never_writes_failed_and_the_next_segment_resumes(self):
        r = self.segment(211, STUB_TRAIN="nccl")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertFalse((self.folder() / "FAILED").exists())
        self.assertIn("job 211: END   train NCCL collective timeout", (self.folder() / "summary.txt").read_text(encoding="utf-8"))
        r = self.segment(212, STUB_TRAIN="finish")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertTrue((self.folder() / "DONE").exists())

    def test_no_new_checkpoint_in_a_segment_stops_the_chain(self):
        r = self.segment(301, STUB_TRAIN="noprogress", LONG_STOP_MARGIN_SEC=3590)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("no new checkpoint", (self.folder() / "FAILED").read_text(encoding="utf-8"))

    def test_a_kill_long_before_the_limit_is_a_failure_and_near_it_a_stop(self):
        r = self.segment(311, STUB_TRAIN="oom")                       # limit about 1800 s, killed at once
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("killed (exit 137)", (self.folder() / "FAILED").read_text(encoding="utf-8"))
        segments = (self.folder() / "segments.txt").read_text(encoding="utf-8").splitlines()
        self.assertEqual(segments[0], "log logs/train_311.log")
        self.assertEqual(len([s for s in segments if s.startswith("wandb ")]), 1)
        (self.folder() / "FAILED").unlink()
        r = self.segment(312, STUB_TRAIN="latekill", LONG_STOP_MARGIN_SEC=3590)   # limit about 9 s
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("RESULT: stopped by time", r.stdout)

    def test_a_segment_killed_with_its_script_keeps_its_log_and_wandb_file(self):
        r = self.segment(321, STUB_TRAIN="killjob")                   # the scheduler kills every process of the job
        self.assertNotEqual(r.returncode, 0)
        run = self.folder()
        self.assertEqual((run / "segments.txt").read_text(encoding="utf-8").splitlines(), ["log logs/train_321.log"])
        self.assertNotIn("END   train", (run / "summary.txt").read_text(encoding="utf-8"))
        r = self.segment(322, STUB_TRAIN="finish")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        segments = (run / "segments.txt").read_text(encoding="utf-8").splitlines()
        self.assertEqual([s for s in segments if s.startswith("log ")], ["log logs/train_321.log", "log logs/train_322.log"])
        wandb = [s for s in segments if s.startswith("wandb ")]
        self.assertEqual(len(wandb), 2)
        self.assertEqual(wandb, sorted(wandb))                       # segment order
        self.assertLess(segments.index(wandb[0]), segments.index("log logs/train_322.log"))
        self.assertTrue((run / "DONE").exists())

    def test_changed_settings_and_small_gpu_are_refused(self):
        self.assertEqual(self.segment(401, STUB_TRAIN="crash").returncode, 1)
        (self.folder() / "FAILED").unlink()
        r = self.segment(402, STUB_TRAIN="finish", LONG_EVAL_EVERY=20)
        self.assertEqual(r.returncode, 2)
        self.assertIn("settings differ", r.stdout)
        r = self.segment(403, variant="local12", STUB_TRAIN="finish", STUB_GPU_MIB=GPU_MIB["v100-32"])
        self.assertEqual(r.returncode, 1)
        self.assertIn("too small", (self.folder("local12") / "FAILED").read_text(encoding="utf-8"))

    def test_failed_checks_after_the_final_checkpoint_are_rerun_without_training(self):
        r = self.segment(501, variant="global_frozen", STUB_TRAIN="finish", STUB_SIZE_RC=1)
        run = self.folder("global_frozen")
        self.assertEqual(r.returncode, 1)
        self.assertFalse((run / "DONE").exists() or (run / "FAILED").exists())
        n = self.calls_text().count("-m training.run")
        r = self.segment(502, variant="global_frozen", STUB_TRAIN="crash")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertTrue((run / "DONE").exists())
        self.assertEqual(self.calls_text().count("-m training.run"), n)
        self.assertEqual(self.calls_text().count("check_frozen_router.py"), 2)

    def test_a_stop_signal_never_writes_failed_and_the_next_segment_resumes(self):
        for job, mode in ((701, "preempt"), (702, "usr1")):
            with self.subTest(mode=mode):
                before = self.calls_text().count("stub got TERM")
                r = self.segment(job, STUB_TRAIN=mode)
                self.assertGreater(self.calls_text().count("stub got TERM"), before)     # the training process got TERM
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                self.assertFalse((self.folder() / "FAILED").exists())
                self.assertFalse((self.folder() / "DONE").exists())
                self.assertIn(f"job {job}: END   train stopped by a signal (preemption or time limit)",
                              (self.folder() / "summary.txt").read_text(encoding="utf-8"))
        r = self.segment(703, STUB_VERIFY_TERM=1, STUB_TRAIN="crash")        # TERM while the data check runs
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertFalse((self.folder() / "FAILED").exists())
        self.assertIn("job 703: END   stopped by a signal (the datasets do not match",
                      (self.folder() / "summary.txt").read_text(encoding="utf-8"))
        r = self.segment(704, STUB_TRAIN="finish")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertTrue((self.folder() / "DONE").exists())
        self.assertIn("job 704: START train from complete step 20,", (self.folder() / "summary.txt").read_text(encoding="utf-8"))

    def test_a_requeued_attempt_keeps_the_log_of_the_first(self):
        r = self.segment(721, STUB_TRAIN="preempt")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        r = self.segment(721, STUB_TRAIN="finish", SLURM_RESTART_COUNT=1)       # Slurm requeues with the same job id
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        segments = (self.folder() / "segments.txt").read_text(encoding="utf-8").splitlines()
        self.assertEqual([s for s in segments if s.startswith("log ")], ["log logs/train_721.log", "log logs/train_721r1.log"])
        self.assertTrue((self.folder() / "logs" / "train_721.log").exists() and (self.folder() / "DONE").exists())
        self.assertIn("job 721r1: START train from complete step 10,", (self.folder() / "summary.txt").read_text(encoding="utf-8"))

    def test_a_code_update_during_training_does_not_cut_the_segment_short(self):
        copy = self.tmp / "long_run.sh"
        shutil.copy(ROOT / "slurm" / "long_run.sh", copy)
        r = self.run_script(posix(copy), "dense", **{**self.SETTINGS, "SLURM_JOB_ID": 731, "STUB_TRAIN": "finish", "STUB_CLOBBER": posix(copy)})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(copy.stat().st_size, 0)
        self.assertTrue((self.folder() / "DONE").exists())

    def test_prune_keeps_every_10000th_step_and_the_two_newest_complete_ones(self):
        ck = self.runs / "long_dense_s0_40000" / "train" / "long_dense_s0_40000" / "checkpoints"
        for step in (0, 10000, 20000, 20010, 20020, 20030):
            (ck / f"step_{step}").mkdir(parents=True)
            (ck / f"step_{step}" / ".metadata").touch()
        (ck / "step_20040").mkdir()                                       # half written, no .metadata
        (ck / "preemption_state").mkdir()
        for d in ck.iterdir():                                            # a copy made the highest step the oldest folder
            os.utime(d, (1000 if d.name == "step_20030" else 2000,) * 2)
        r = self.segment(711, STUB_TRAIN="stop", LONG_STEPS=40000, LONG_EVAL_EVERY=40000, LONG_STOP_MARGIN_SEC=3590)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("START train from complete step 20030,", r.stdout)
        self.assertEqual(sorted(p.name for p in ck.iterdir()),
                         sorted(["preemption_state"] + [f"step_{s}" for s in (0, 10000, 20000, 20020, 20030, 20040)]))
        self.assertTrue((ck / "step_20040" / ".metadata").exists())       # written by this segment
        newest = (ck / "step_20030").stat().st_mtime                      # touched before training, so fairchem loads it
        self.assertGreater(newest, max((ck / f"step_{s}").stat().st_mtime for s in (10000, 20000, 20020)))


class SubmitChainTests(ShellCase):
    ARGS = ["--steps", 300000, "--seed", 1, "--segments", 3, "--hours", 47, "--eval-every", 10000, "--ckpt-every", 10000]

    def submit(self, variant="dense", *extra, args=None, **env):
        return self.run_script("submit_chain.sh", variant, *(self.ARGS if args is None else args), *extra, **env)

    def sbatch_calls(self):
        return [c for c in self.calls_text().splitlines()]

    def test_refuses_without_each_required_option(self):
        for i in range(0, len(self.ARGS), 2):
            with self.subTest(missing=self.ARGS[i]):
                r = self.submit(args=self.ARGS[:i] + self.ARGS[i + 2:])
                self.assertEqual(r.returncode, 2)
                self.assertIn(f"{self.ARGS[i]} is required", r.stdout)
        for args in (self.ARGS[:-1], self.ARGS + ["--bogus", 1], [a if a != 47 else 49 for a in self.ARGS]):
            self.assertEqual(self.submit(args=args).returncode, 2)
        self.assertEqual(self.submit("local24").returncode, 2)
        for env, rc in ((dict(LONG_SHARED=""), 2), (dict(LONG_PY=""), 2), (dict(LONG_SHARED=posix(self.tmp / "absent")), 1)):
            with self.subTest(env=env):
                self.assertEqual(self.submit(**env).returncode, rc)
        self.assertEqual(self.sbatch_calls(), [])

    def test_chain_uses_afterany_and_the_variant_gpu(self):
        for variant in VARIANTS + NEW_VARIANTS:
            with self.subTest(variant=variant):
                self.calls.unlink(missing_ok=True)
                r = self.submit(variant)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                calls = self.sbatch_calls()
                self.assertEqual(len(calls), 3)
                ids = re.findall(r"segment \d of 3: job (\d+)", r.stdout)
                self.assertNotIn("--dependency", calls[0])
                self.assertIn(f"--dependency=afterany:{ids[0]}", calls[1])
                self.assertIn(f"--dependency=afterany:{ids[1]}", calls[2])
                feat = {"element": FEAT_80, "local12": FEAT_80, "local6": FEAT_48, "local_global": FEAT_48, "local3": FEAT_48,
                        "element_local": FEAT_48}.get(variant, FEAT_40)
                for c in calls:
                    self.assertIn(BABEL.format(ranks=1, feat=feat, name=f"long_{variant}_s1_300000", shared=posix(self.tmp / "shared")), c)
                    for setting in (f"LONG_VARIANT={variant}", "LONG_STEPS=300000", "LONG_SEED=1", "LONG_EVAL_EVERY=10000",
                                    "LONG_CKPT_EVERY=10000", "LONG_SEGMENT_HOURS=47", "LONG_SHARED=" + posix(self.tmp / "shared"),
                                    "LONG_PY=" + posix(self.bin / "python")):
                        self.assertIn(setting, c)
                    self.assertTrue(c.endswith("slurm/long_run.job"))
                    self.assertNotIn("afterok", c)
                    self.assertNotIn("--exclude", c)
                self.assertIn(" ".join(ids), (self.runs / f"long_{variant}_s1_300000" / "chains.txt").read_text(encoding="utf-8"))
                self.assertGreaterEqual(min(FEATURE_MIB[f] for f in feat.split("|")), min_mib("long_run.sh")[variant])
                self.assertNotIn("LONG_VAL_LIST", calls[0])

    def test_list_variables_reach_the_segments(self):
        r = self.submit("dense", LONG_TRAIN_LIST="/x/a.txt", LONG_VAL_LIST="/x/b.txt", LONG_VAL_SPLIT="val")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("data: train /x/a.txt, validation /x/b.txt from val", r.stdout)
        for c in self.sbatch_calls():
            self.assertIn("LONG_TRAIN_LIST=/x/a.txt,LONG_VAL_LIST=/x/b.txt,LONG_VAL_SPLIT=val", c)

    def test_feature_and_exclude_overrides(self):
        r = self.submit("element", LONG_FEAT="VRAM_48GB", LONG_EXCLUDE="babel-x9-28,babel-x9-24")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("3 segments of at most 47 h on 1 GPU(s) of one node, feature VRAM_48GB; Babel charges no SU", r.stdout)
        for c in self.sbatch_calls():
            self.assertIn("--constraint=VRAM_48GB --cpus-per-gpu=4", c)
            self.assertIn("--exclude=babel-x9-28,babel-x9-24 --export=", c)
        self.assertGreaterEqual(FEATURE_MIB["VRAM_48GB"], min_mib("long_run.sh")["element"])

    def test_dry_run_submits_nothing(self):
        r = self.submit("local12", "--dry-run")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn(f"3 segments of at most 47 h on 1 GPU(s) of one node, feature {FEAT_80}; Babel charges no SU", r.stdout)
        calls = self.sbatch_calls()
        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0].startswith("--test-only " + BABEL.format(ranks=1, feat=FEAT_80, name="long_local12_s1_300000",
                                                                         shared=posix(self.tmp / "shared"))))
        self.assertFalse(self.runs.exists())

    def test_refuses_a_second_chain_and_a_failed_run(self):
        r = self.submit(STUB_QUEUED="777")
        self.assertEqual(r.returncode, 1)
        self.assertIn("already queued", r.stdout)
        run = self.runs / "long_dense_s1_300000"
        run.mkdir(parents=True)
        (run / "FAILED").write_text("x", encoding="utf-8")
        self.assertEqual(self.submit().returncode, 1)
        (run / "FAILED").unlink()
        (run / "DONE").write_text("x", encoding="utf-8")
        self.assertEqual(self.submit().returncode, 0)
        self.assertEqual(self.sbatch_calls(), [])


SPLIT = "training.split_sampler.SplitBatchSampler"
RANK_ARGS = ("job.scheduler.ranks_per_node=2", f"train_dataloader.batch_sampler_fn._target_={SPLIT}",
             f"eval_dataloader.batch_sampler_fn._target_={SPLIT}")
L40S2 = dict(LONG_RANKS=2, STUB_GPU_COUNT=2, STUB_GPU_MIB=GPU_MIB["l40s-48"])


class TwoRankLongRunTests(LongRunTests.__base__):
    SETTINGS = LongRunTests.SETTINGS
    segment, folder = LongRunTests.segment, LongRunTests.folder

    def test_two_ranks_launch_ddp_with_the_split_sampler_and_check_once_on_one_process(self):
        env = self.tmp / "env.txt"
        r = self.segment(601, variant="local_global", STUB_TRAIN="finish", STUB_ENV=posix(env), **L40S2)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        run = self.folder("local_global")
        self.assertTrue((run / "DONE").exists())
        calls = self.calls_text().splitlines()
        train = [c for c in calls if "-m training.run" in c]
        self.assertEqual(len(train), 1)
        for arg in RANK_ARGS:
            self.assertIn(arg, train[0])
        self.assertTrue(train[0].endswith(" ".join(RANK_ARGS)))
        self.assertNotIn("max_atoms", train[0])                          # 450 atoms per step, as on one GPU
        size = [c for c in calls if "check_checkpoint.py" in c]
        self.assertEqual(len(size), 1)                                   # once, in one process
        self.assertNotIn("ranks_per_node", size[0])
        lines = env.read_text(encoding="utf-8").splitlines()
        self.assertIn("PYTHONUNBUFFERED=1 -m training.run", lines)
        self.assertIn("PYTHONUNBUFFERED=unset scripts/check_pilot_data.py verify", lines)
        self.assertIn("PYTHONUNBUFFERED=unset audit/check_checkpoint.py " + posix(run / "train" / run.name / "checkpoints/final/inference_ckpt.pt"), lines)
        settings = (run / "settings.txt").read_text(encoding="utf-8").splitlines()[0]
        self.assertTrue(settings.endswith(" ranks=2 batch=one-GPU batches of 450 atoms split over 2 GPUs"), settings)
        self.assertIn("2 ranks on 2 GPUs Stub GPU, smallest 46068 MiB", (run / "summary.txt").read_text(encoding="utf-8"))

    def test_two_ranks_check_every_gpu_and_the_gpu_count(self):
        for variant, extra, reason in (("local12", dict(STUB_GPU_MIB=GPU_MIB["v100-32"]), "too small for local12 (need at least 40000"),
                                       ("local12", dict(STUB_GPU_COUNT=1), "needs 2 GPUs in the job, it has 1"),
                                       ("element", dict(STUB_GPU_COUNT=3), "needs 2 GPUs in the job, it has 3")):
            with self.subTest(variant=variant, extra=extra):
                r = self.segment(611, variant=variant, STUB_TRAIN="finish", **{**L40S2, **extra})
                self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
                self.assertIn(reason, (self.folder(variant) / "FAILED").read_text(encoding="utf-8"))
                (self.folder(variant) / "FAILED").unlink()
        r = self.segment(612, variant="local12", STUB_TRAIN="finish", **L40S2)        # 46,068 MiB per GPU meets 40,000
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        r = self.segment(613, variant="dense", STUB_TRAIN="finish", **{**L40S2, "STUB_GPU_MIB": GPU_MIB["v100-32"]})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)                         # the V100 variants keep 31,000 per GPU

    def test_a_run_keeps_its_rank_count(self):
        r = self.segment(621, variant="local_global", STUB_TRAIN="stop", LONG_STOP_MARGIN_SEC=3590, STUB_GPU_MIB=GPU_MIB["l40s-48"])
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        r = self.segment(622, variant="local_global", STUB_TRAIN="finish", **L40S2)
        self.assertEqual(r.returncode, 2)
        self.assertIn("settings differ", r.stdout)
        r = self.segment(623, variant="element", STUB_TRAIN="stop", LONG_STOP_MARGIN_SEC=3590, **L40S2)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        for ranks in ("", "1"):
            r = self.segment(624, variant="element", STUB_TRAIN="finish", LONG_RANKS=ranks, STUB_GPU_MIB=GPU_MIB["l40s-48"])
            self.assertEqual(r.returncode, 2)
            self.assertIn("settings differ", r.stdout)
        r = self.segment(625, variant="element", STUB_TRAIN="finish", **L40S2)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertTrue((self.folder("element") / "DONE").exists())

    def test_rank_count_must_be_one_or_two(self):
        for ranks in ("3", "0", "two"):
            r = self.segment(631, variant="local12", STUB_TRAIN="finish", LONG_RANKS=ranks)
            self.assertEqual(r.returncode, 2)
            self.assertIn("LONG_RANKS must be 1 or 2", r.stdout)
        self.assertFalse(self.runs.exists())
        self.assertEqual(self.calls_text(), "")

    def test_one_rank_keeps_the_one_gpu_memory_floors(self):
        floors = min_mib("long_run.sh")
        self.assertEqual((floors["local12"], floors["local6"], floors["element"], floors["local_global"]), (79000, 44000, 44000, 44000))
        l40s = dict(STUB_GPU_MIB=GPU_MIB["l40s-48"])
        for ranks in ({}, {"LONG_RANKS": 1}):
            with self.subTest(ranks=ranks):
                r = self.segment(641, variant="local12", STUB_TRAIN="finish", **l40s, **ranks)
                self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
                self.assertIn("too small for local12 (need at least 79000 MiB)", (self.folder("local12") / "FAILED").read_text(encoding="utf-8"))
                self.assertNotIn("-m training.run", self.calls_text())
                shutil.rmtree(self.runs)
        for variant in ("local6", "element", "local_global") + NEW_VARIANTS:
            with self.subTest(variant=variant):
                r = self.segment(642, variant=variant, STUB_TRAIN="finish", STUB_GPU_MIB=GPU_MIB["v100-32"])
                self.assertEqual(r.returncode, 1)
                self.assertIn(f"too small for {variant} (need at least 44000 MiB)", (self.folder(variant) / "FAILED").read_text(encoding="utf-8"))
                r = self.segment(643, variant=variant, STUB_TRAIN="finish", **l40s)
                self.assertEqual(r.returncode, 1)                      # the FAILED marker of the V100 attempt stops it
                (self.folder(variant) / "FAILED").unlink()
                r = self.segment(644, variant=variant, STUB_TRAIN="finish", **l40s)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


class TwoRankSubmitTests(SubmitChainTests.__base__):
    ARGS = SubmitChainTests.ARGS
    submit, sbatch_calls = SubmitChainTests.submit, SubmitChainTests.sbatch_calls

    def test_two_gpus_of_one_node_with_48_gb_or_more(self):
        for variant in ("local12", "local_global", "local6", "element") + NEW_VARIANTS:
            with self.subTest(variant=variant):
                self.calls.unlink(missing_ok=True)
                r = self.submit(variant, LONG_RANKS=2)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                self.assertIn(f"3 segments of at most 47 h on 2 GPU(s) of one node, feature {FEAT_48}", r.stdout)
                calls = self.sbatch_calls()
                self.assertEqual(len(calls), 3)
                for c in calls:
                    self.assertIn(BABEL.format(ranks=2, feat=FEAT_48, name=f"long_{variant}_s1_300000", shared=posix(self.tmp / "shared")), c)
                    self.assertIn(",LONG_RANKS=2", c)
                self.assertIn(f"(3 x 47 h, 2 x {FEAT_48}, Babel)",
                              (self.runs / f"long_{variant}_s1_300000" / "chains.txt").read_text(encoding="utf-8"))
                self.assertGreaterEqual(FEATURE_MIB["VRAM_48GB"], 40000)
        r = self.submit("local12", "--dry-run", LONG_RANKS=2)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertTrue(self.sbatch_calls()[-1].startswith("--test-only ") and "--gres=gpu:2 " in self.sbatch_calls()[-1])

    def test_every_other_rank_count_is_refused(self):
        for variant, env in (("dense", dict(LONG_RANKS=2)), ("global_frozen", dict(LONG_RANKS=2)),
                             ("element", dict(LONG_RANKS=3)), ("element", dict(LONG_RANKS="x")), ("local12", dict(LONG_RANKS=0))):
            with self.subTest(variant=variant, env=env):
                self.calls.unlink(missing_ok=True)
                self.assertEqual(self.submit(variant, **env).returncode, 2)
                self.assertEqual(self.sbatch_calls(), [])


@unittest.skipUnless(BASH and shutil.which("git"), "needs bash and git")
class SingleGpuUnchangedTests(ShellCase):
    """With LONG_RANKS unset or 1, long_run.sh calls python exactly as before the DDP change (commit 8ebe5fe).
    The Babel port changed every sbatch option of submit_chain.sh on purpose, so that script is not compared."""
    BEFORE = "8ebe5fe"

    def old_script(self, name):
        r = subprocess.run(["git", "show", f"{self.BEFORE}:slurm/{name}"], cwd=ROOT, capture_output=True)
        if r.returncode:
            self.skipTest(f"commit {self.BEFORE} is not in this clone")
        path = self.tmp / "old" / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(r.stdout)
        return path

    def record(self, script_path, args, env):
        """calls, settings and segments of one script run; the run folder is removed afterwards for the next run."""
        base = {k: v for k, v in os.environ.items() if not k.startswith(("LONG_", "STUB_", "SLURM_"))}
        base.update(PATH=os.pathsep.join([str(self.bin), str(Path(BASH).parent), base["PATH"]]),
                    LONG_SHARED=posix(self.tmp / "shared"), LONG_REPO=posix(ROOT), LONG_RUNS_DIR=posix(self.runs),
                    LONG_PY=posix(self.bin / "python"), STUB_CALLS=posix(self.calls), STUB_COUNTER=posix(self.tmp / "n"),
                    **{k: str(v) for k, v in env.items()})
        r = subprocess.run([BASH, posix(script_path), *map(str, args)], env=base, capture_output=True, text=True, timeout=180,
                           start_new_session=True)
        # W&B folder names carry the time; chains.txt starts with the time and the user
        files = {p.relative_to(self.runs).as_posix(): re.sub(r"offline-run-\d+", "offline-run-T", p.read_text(encoding="utf-8"))
                 for p in sorted(self.runs.rglob("*.txt")) if p.name in ("settings.txt", "segments.txt")}
        files.update({p.relative_to(self.runs).as_posix(): re.sub(r"^\S+ \S+ \S+ ", "", p.read_text(encoding="utf-8"), flags=re.M)
                      for p in self.runs.rglob("chains.txt")})
        out = dict(rc=r.returncode, calls=self.calls_text(), files=files,
                   stdout=re.sub(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d ", "", r.stdout, flags=re.M))
        self.calls.unlink(missing_ok=True)
        (self.tmp / "n").unlink(missing_ok=True)
        shutil.rmtree(self.runs, ignore_errors=True)
        return out

    def test_long_run_segment_is_unchanged(self):
        old = self.old_script("long_run.sh")
        settings = dict(LONG_STEPS=40, LONG_SEED=0, LONG_EVAL_EVERY=40, LONG_CKPT_EVERY=10, LONG_SEGMENT_HOURS=1, SLURM_JOB_ID=701)
        for variant, train in (("dense", "finish"), ("local_global", "finish"), ("element", "crash")):
            for ranks in ({}, {"LONG_RANKS": 1}, {"LONG_RANKS": ""}):
                with self.subTest(variant=variant, ranks=ranks):
                    env = {**settings, "STUB_TRAIN": train, **ranks}
                    before, after = self.record(old, [variant], env), self.record(ROOT / "slurm/long_run.sh", [variant], env)
                    self.assertEqual((before["rc"], before["calls"], before["files"]), (after["rc"], after["calls"], after["files"]))
                    self.assertIn("-m training.run", after["calls"])
                    # the code hash covers the changed scripts; the stop time and elapsed seconds depend on the clock
                    # the driver line is new on the Babel branch
                    vary = re.compile(r"code sha256 \w+|\d+ s\b|^job \d+: driver .*\n", re.M)
                    self.assertEqual(vary.sub("", before["stdout"]), vary.sub("", after["stdout"]))


class LaunchFileTests(unittest.TestCase):
    def test_shell_scripts_keep_team_files_group_writable(self):
        for script in ("long_run.sh", "submit_chain.sh", "pilot.sh"):
            self.assertIn("\numask 002", (ROOT / "slurm" / script).read_text(encoding="utf-8"), script)

    def test_gpu_guards_agree_between_pilot_and_long_runs(self):
        self.assertEqual(min_mib("pilot.sh"), {k: v for k, v in min_mib("long_run.sh").items() if k in VARIANTS})
        self.assertEqual(set(min_mib("long_run.sh")), set(VARIANTS + NEW_VARIANTS))
        self.assertEqual({min_mib("long_run.sh")[v] for v in NEW_VARIANTS}, {min_mib("long_run.sh")["local6"]})

    def test_wave1_job_files(self):
        guards = min_mib("pilot.sh")
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                text = (ROOT / "slurm" / f"wave1_{variant}.job").read_text(encoding="utf-8")
                new = variant in ("element", "local12", "local_global")
                gpu = "h100-80" if variant in ("local6", "element", "local12", "local_global") else "v100-32"
                self.assertIn("#SBATCH -A che260063p", text)
                self.assertIn(f"#SBATCH --gpus={gpu}:1", text)
                self.assertGreaterEqual(GPU_MIB[gpu], guards[variant])
                self.assertIn("#SBATCH -t 48:00:00", text)
                self.assertIn(f"#SBATCH --array={'0-4' if new else '3-4'}", text)
                self.assertIn("#SBATCH --mail-type=ALL,TIME_LIMIT_80", text)
                self.assertIn("#SBATCH --mail-user=anshulk@andrew.cmu.edu", text)
                self.assertIn("export PILOT_RUN_PREFIX=final", text)
                self.assertIn("export PILOT_STEPS=${PILOT_STEPS:-50000}", text)
                self.assertNotIn("PILOT_SEED", text)      # the seed is the array task id
                self.assertTrue(text.rstrip().endswith(f'/slurm/pilot.sh" {variant}'))

    @unittest.skipUnless(BASH, "needs bash")
    def test_pilot_overrides_read_val_by_default(self):
        script = 'REPO=/r OMOL_DATA_ROOT=/d; source slurm/pilot_data_overrides.sh; printf "%s\\n" "${DATA_OVERRIDES[@]}"'
        out = subprocess.run([BASH, "-c", script], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
        t, v = "train_dataset.dataset_configs.omol.splits.train", "val_dataset.dataset_configs.omol.splits.val"
        self.assertEqual(out, [f"{t}.sample_n=null", f"{t}.no_shuffle=true", f"{t}.metadata_path=/d/pilot/train_4M_index.npz",
                               f"{t}.subset_to=[{{metadata_key:index,op:in,rhv:/r/manifests/pilot_train_200k.txt}}]",
                               f"{v}.src=/d/val", f"{v}.sample_n=null", f"{v}.no_shuffle=true",
                               f"{v}.metadata_path=/d/pilot/val_index.npz",
                               f"{v}.subset_to=[{{metadata_key:index,op:in,rhv:/r/manifests/pilot_val_5k.txt}}]"])

    def test_long_run_job_file(self):
        text = (ROOT / "slurm" / "long_run.job").read_text(encoding="utf-8")
        for line in ("#SBATCH -A bapoczos", "#SBATCH -p preempt", "#SBATCH --qos=preempt_qos", "#SBATCH --gres=gpu:1", "#SBATCH --requeue",
                     "#SBATCH --signal=B:USR1@90", "#SBATCH --open-mode=append", "#SBATCH --output=/data/user_data/anshulk/mlip/logs/",
                     "#SBATCH --mail-type=BEGIN,END,FAIL", "#SBATCH --mail-user=anshulk@andrew.cmu.edu", "\nexec bash "):
            self.assertIn(line, text)
        self.assertNotIn("ocean", text)
        self.assertTrue(text.rstrip().endswith('/slurm/long_run.sh" "${LONG_VARIANT:-}"'))


class SampleManifestTests(unittest.TestCase):
    def test_manifests_combine_and_must_not_overlap(self):
        m = ROOT / "manifests"
        self.assertEqual(set(check_pilot_data.load_samples(None)), {"pilot_train_200k.txt", "pilot_val_5k.txt"})
        both = check_pilot_data.load_samples([m / "long_samples.json", m / "pilot_samples.json"])
        self.assertEqual(set(both), {"long_train_1200k.txt", "select_val_5k.txt", "pilot_train_200k.txt", "pilot_val_5k.txt"})
        with self.assertRaises(ValueError):
            check_pilot_data.load_samples([m / "pilot_samples.json", m / "pilot_samples.json"])

    def test_segment_record_is_strict(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "segments.txt").write_text("log logs/a.log\nwandb train/x/run.wandb\nlog logs/b.log\n", encoding="utf-8")
            self.assertEqual(cm.segment_record(run), {"logs": ["logs/a.log", "logs/b.log"], "wandb": ["train/x/run.wandb"]})
            (run / "segments.txt").write_text("checkpoint x\n", encoding="utf-8")
            with self.assertRaises(cm.CollectionError):
                cm.segment_record(run)


if __name__ == "__main__":
    unittest.main()
