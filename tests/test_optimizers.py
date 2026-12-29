import importlib.util
import io
import zipfile
import tempfile
import unittest
from pathlib import Path

from tensorbudget.calibration import build_calibration, evidence_record
from tensorbudget.checkpoint import checkpoint_info
from tensorbudget.common import BudgetError
from tensorbudget.estimate import estimate
from tensorbudget.execution import run
from tensorbudget.planner import Planner
from tensorbudget.schema import Workload
from test_calibration import record
from test_checkpoint import work, verified
from test_core import profile


def configured(kind, settings, steps=12, micro=4):
    value = work(kind, steps, micro)
    value["task"]["optimizer"] = settings
    return value


class OptimizerSchemaTests(unittest.TestCase):
    def test_state_memory_and_canonical_default(self):
        plain = Workload.parse(work())
        explicit = Workload.parse(configured("numpy_mlp", {"kind": "sgd", "momentum": 0}))
        self.assertEqual(plain.data, explicit.data)
        base = estimate(plain, "fp64", 4)
        for config, slots in [({"kind": "sgd", "momentum": .8}, 1), ({"kind": "adamw"}, 2)]:
            stateful = estimate(Workload.parse(configured("numpy_mlp", config)), "fp64", 4)
            self.assertEqual(stateful["optimizer_state_bytes"], slots*base["model_bytes"])
            self.assertGreater(stateful["peak_bytes"], base["peak_bytes"])

    def test_reject_invalid_settings(self):
        for settings in ({"kind": "sgd", "momentum": 1}, {"kind": "adamw", "beta2": 1}, {"kind": "adamw", "epsilon": 0},
                         {"kind": "sgd", "nesterov": True}, {"kind": "adam"}, {"kind": "adamw", "weight_decay": 100}):
            with self.subTest(settings=settings), self.assertRaises(BudgetError):
                Workload.parse(configured("numpy_mlp", settings))
        value = configured("numpy_mlp", {"kind": "adamw"})
        value["task"]["mode"] = "inference"
        with self.assertRaises(BudgetError):
            Workload.parse(value)

    def test_calibration_separated(self):
        snapshot = build_calibration([record(n, .8) for n in range(60,66)])
        plan = Planner(profile(),snapshot).plan(Workload.parse(configured("numpy_mlp", {"kind": "adamw"}))).data
        self.assertEqual(plan["candidates"][0]["estimate"]["calibration"]["status"], "NO_MATCH")


@unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy required")
class StateTests(unittest.TestCase):
    def resume_check(self, kind, settings):
        import numpy as np
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            checkpoint = root/"state.npz"
            first = run(verified(configured(kind, settings, 5, 1)), checkpoint=checkpoint, checkpoint_every=2)
            self.assertEqual(first["status"], "RUN_COMPLETED", first)
            info = checkpoint_info(checkpoint)
            self.assertEqual(info["schema_version"], 2)
            self.assertEqual(info["completed_updates"], 5)
            self.assertEqual(len(info["optimizer"]["state"]), 8 if settings["kind"] == "adamw" else 4)
            resumed = root/"resumed.npz"
            full = root/"full.npz"
            final = run(verified(configured(kind, settings, 12, 8), resume=checkpoint), resumed, resume=checkpoint)
            self.assertEqual(final["status"], "RUN_COMPLETED", final)
            self.assertEqual(final["result"]["session_updates"], 7)
            self.assertEqual(final["result"]["training_samples_processed"], 96)
            direct = run(verified(configured(kind, settings, 12, 8)), full)
            self.assertEqual(direct["status"], "RUN_COMPLETED", direct)
            with np.load(resumed) as a, np.load(full) as b:
                for key in a.files:
                    np.testing.assert_allclose(a[key], b[key], atol=1e-10, rtol=1e-10)

    def test_numpy_momentum_resume(self):
        self.resume_check("numpy_mlp", {"kind": "sgd", "momentum": .85})

    def test_numpy_adamw_resume(self):
        self.resume_check("numpy_mlp", {"kind": "adamw", "weight_decay": .03})

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch required")
    def test_torch_momentum_resume(self):
        self.resume_check("torch_mlp", {"kind": "sgd", "momentum": .85})

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch required")
    def test_torch_adamw_resume(self):
        self.resume_check("torch_mlp", {"kind": "adamw", "weight_decay": .03})

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch required")
    def test_numpy_matches_torch(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as folder:
            for settings in ({"kind": "sgd", "momentum": .85}, {"kind": "adamw", "weight_decay": .03}):
                a, b = Path(folder)/"numpy.npz", Path(folder)/"torch.npz"
                a.unlink(missing_ok=True)
                b.unlink(missing_ok=True)
                self.assertEqual(run(verified(configured("numpy_mlp", settings)), a)["status"], "RUN_COMPLETED")
                self.assertEqual(run(verified(configured("torch_mlp", settings)), b)["status"], "RUN_COMPLETED")
                with np.load(a) as left, np.load(b) as right:
                    for key in left.files:
                        np.testing.assert_allclose(left[key], right[key], rtol=1e-10, atol=1e-10)

    def test_optimizer_tamper_and_settings_mismatch(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder)/"state.npz"
            opt = {"kind": "adamw"}
            self.assertEqual(run(verified(configured("numpy_mlp", opt, 5)), checkpoint=checkpoint)["status"], "RUN_COMPLETED")
            bad = verified(configured("numpy_mlp", {"kind": "adamw", "beta1": .7}), resume=checkpoint)
            self.assertEqual(bad["status"], "PROBE_FAILED")
            with np.load(checkpoint) as archive:
                values = {key: archive[key] for key in archive.files}
            values["exp_avg_w1"][0,0] += 1
            np.savez(checkpoint, **values)
            bad = verified(configured("numpy_mlp", opt), resume=checkpoint)
            self.assertEqual(bad["status"], "PROBE_FAILED")

    def test_reject_forged_optimizer_npy_header(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder)/"state.npz"
            opt = {"kind": "adamw"}
            self.assertEqual(run(verified(configured("numpy_mlp", opt, 5)), checkpoint=checkpoint)["status"], "RUN_COMPLETED")
            target = "exp_avg_w1.npy"
            with zipfile.ZipFile(checkpoint) as archive:
                data = {name: archive.read(name) for name in archive.namelist()}
            header = io.BytesIO()
            np.lib.format.write_array_header_1_0(header, {"descr": "<f8", "fortran_order": False, "shape": (10**10, 10**10)})
            data[target] = header.getvalue()
            with zipfile.ZipFile(checkpoint, "w") as archive:
                for name, content in data.items():
                    archive.writestr(name, content)
            result = verified(configured("numpy_mlp", opt), resume=checkpoint)
            self.assertEqual(result["status"], "PROBE_FAILED")
            self.assertIn("NPY header", result["observations"][0]["reason"])

    def test_calibration_record(self):
        plan = verified(configured("numpy_mlp", {"kind": "adamw"}))
        report = run(plan)
        entry = evidence_record(plan, report)
        self.assertEqual(entry["key"]["optimizer"]["kind"], "adamw")
        self.assertEqual(build_calibration([entry])["groups"][0]["key"]["optimizer"]["kind"], "adamw")
