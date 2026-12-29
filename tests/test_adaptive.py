import copy
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tensorbudget.adaptive import adaptive_run
from tensorbudget.common import BudgetError
from tensorbudget.execution import _run_worker, run
from tensorbudget.checkpoint import checkpoint_info
from test_checkpoint import work, verified


@unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy required")
class AdaptiveTests(unittest.TestCase):
    def spec(self, kind="numpy_mlp"):
        w = work(kind=kind, steps=9, micro=8)
        w["task"]["optimizer"] = {"kind": "adamw"}
        w["permitted"]["micro_batches"] = [1, 2, 4, 8]
        return w

    def _recover(self, kind):
        import numpy as np
        spec = self.spec(kind)
        plan = verified(spec)
        original = _run_worker
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state, artifact, reference = (root/name for name in ("state.npz","recovered.npz","full.npz"))

            def interrupted(workload, candidate, probe, timeout, limit, artifact=None, **kwargs):
                if not probe and candidate["micro_batch"] == 8:
                    short = copy.deepcopy(workload)
                    short["task"]["steps"] = 3
                    result = original(short,candidate,False,timeout,limit,None,**kwargs)
                    self.assertEqual(result["status"],"PASSED")
                    self.assertEqual(checkpoint_info(kwargs["checkpoint"])["completed_updates"],3)
                    return {"status":"BUDGET_EXCEEDED","reason":"injected failure after committed step"}
                return original(workload,candidate,probe,timeout,limit,artifact,**kwargs)

            with patch("tensorbudget.adaptive._run_worker",side_effect=interrupted):
                report = adaptive_run(plan,checkpoint=state,artifact=artifact)
            self.assertEqual(report["status"],"RUN_COMPLETED",report)
            self.assertEqual([a["micro_batch"] for a in report["attempts"]],[8,4])
            self.assertEqual(report["attempts"][0]["committed_step"],3)
            self.assertEqual(report["attempts"][1]["resumed_from_step"],3)
            self.assertEqual(report["attempts"][1]["probe"]["status"],"PASSED")
            self.assertEqual(report["result"]["committed_updates"],9)
            self.assertEqual(report["result"]["session_updates"],6)
            self.assertEqual(report["checkpoint"]["completed_updates"],9)
            spec["permitted"]["micro_batches"] = [4]
            self.assertEqual(run(verified(spec),reference)["status"],"RUN_COMPLETED")
            with np.load(artifact) as a,np.load(reference) as b:
                for key in a.files:
                    np.testing.assert_allclose(a[key],b[key],atol=1e-10,rtol=1e-10)

    def test_real_numpy_training_and_retry_after_committed_checkpoint(self):
        self._recover("numpy_mlp")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch required")
    def test_real_torch_training_and_retry_after_committed_checkpoint(self):
        self._recover("torch_mlp")

    def test_not_retrying_nonresource_failure(self):
        plan = verified(self.spec())
        with tempfile.TemporaryDirectory() as directory:
            with patch("tensorbudget.adaptive._run_worker",return_value={"status":"ERROR"}) as worker:
                report = adaptive_run(plan,checkpoint=Path(directory)/"state.npz")
            self.assertEqual(report["status"],"RUN_FAILED")
            self.assertEqual(worker.call_count,1)
            self.assertIsNone(report["checkpoint"])

    def test_attempt_limit_and_no_dtype_change(self):
        spec = self.spec()
        spec["permitted"]["dtypes"] = ["fp64","fp32"]
        plan = verified(spec)
        with tempfile.TemporaryDirectory() as directory:
            with patch("tensorbudget.adaptive._run_worker",return_value={"status":"OOM"}):
                report = adaptive_run(plan,checkpoint=Path(directory)/"state.npz",max_attempts=2)
            self.assertEqual([a["dtype"] for a in report["attempts"]],["fp64","fp64"])
            self.assertEqual([a["micro_batch"] for a in report["attempts"]],[8,4])
            self.assertEqual(report["status"],"RUN_FAILED")

    def test_initial_success_and_checkpoint_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory)/"state.npz"
            plan = verified(self.spec())
            report = adaptive_run(plan,checkpoint=state)
            self.assertEqual(report["status"],"RUN_COMPLETED")
            self.assertEqual(len(report["attempts"]),1)
            self.assertEqual(report["checkpoint"]["completed_updates"],9)
            with self.assertRaises(BudgetError):
                adaptive_run(plan,checkpoint=state)

    def test_invalid_initial_state(self):
        plan = verified(self.spec())
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(BudgetError):
                adaptive_run(plan,checkpoint=None)
            plan["selected"] = "fp64-mb1"
            with self.assertRaises(BudgetError):
                adaptive_run(plan,checkpoint=Path(directory)/"state.npz")
