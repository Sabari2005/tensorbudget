import importlib.util
import json
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

from tensorbudget.common import BudgetError,GIB
from tensorbudget.cli import main
from tensorbudget.distributed import distributed_plan,distributed_probe,distributed_run
from tensorbudget.execution import run
from tensorbudget.hardware import DeviceProfile
from test_checkpoint import work,verified
from test_core import profile


def spec(steps=8):
    w=work("torch_mlp",steps,2)
    w["budget"].update(host_gib=3,probe_seconds=60,run_seconds=90)
    w["task"]["optimizer"]={"kind":"adamw"}
    w["permitted"]["micro_batches"]=[1,2,4,8]
    return w


class DistributedPlanningTests(unittest.TestCase):
    def test_batch_and_memory(self):
        p=distributed_plan(spec(),2,profile(available=4*GIB))
        self.assertEqual(p["status"],"ESTIMATED")
        self.assertEqual([c["micro_batch"] for c in p["candidates"]],[4,2,1])
        self.assertTrue(all(c["aggregate_estimated_bytes"]>2*c["per_rank_estimated_bytes"] for c in p["candidates"]))
        self.assertEqual(distributed_plan(spec(),2,profile(available=GIB//2))["status"],"INFEASIBLE")

    def test_cli_rejects_report_overwriting_workload(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"work.json"
            original=json.dumps(spec())
            path.write_text(original)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(["distributed-plan","--workload",str(path),"--world-size","2","--out",str(path)]),2)
            self.assertEqual(path.read_text(),original)

    def test_tampered_and_unprobed_plans_refused(self):
        plan=distributed_plan(spec(),2,profile())
        plan["world_size"]=3
        with self.assertRaisesRegex(BudgetError,"invalid distributed plan"):
            distributed_probe(plan)
        fresh=distributed_plan(spec(),2)
        if fresh["runtime_identity"]["torch"]:
            with self.assertRaisesRegex(BudgetError,"passing probe"):
                distributed_run(fresh)

    def test_unsupported_backend(self):
        with self.assertRaises(BudgetError):
            distributed_plan(work(),2,profile())


@unittest.skipUnless(sys.platform=="linux" and importlib.util.find_spec("torch") and importlib.util.find_spec("numpy"),"Linux PyTorch runtime required")
class DistributedRuntimeTests(unittest.TestCase):
    def test_two_rank_equivalence_and_resume(self):
        import numpy as np
        import torch
        if not torch.distributed.is_gloo_available() or DeviceProfile.detect().effective_cores<2:
            self.skipTest("two CPU cores and Gloo required")
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            state,actual,reference=(root/n for n in ("state.npz","actual.npz","reference.npz"))
            w=spec(4)
            initial=distributed_probe(distributed_plan(w,2))
            self.assertEqual(initial["status"],"PROBE_PASSED",initial)
            first=distributed_run(initial,checkpoint=state,checkpoint_every=2)
            self.assertEqual(first["status"],"RUN_COMPLETED",first)
            w=spec(8)
            plan=distributed_probe(distributed_plan(w,2),resume=state)
            self.assertEqual(plan["status"],"PROBE_PASSED",plan)
            resumed=distributed_run(plan,actual,resume=state)
            self.assertEqual(resumed["status"],"RUN_COMPLETED",resumed)
            self.assertEqual(resumed["result"]["session_updates"],4)
            self.assertEqual(len({r["parameter_digest"] for r in resumed["result"]["ranks"]}),1)
            self.assertEqual(len({r["training_state_digest"] for r in resumed["result"]["ranks"]}),1)
            self.assertEqual(run(verified(w),reference)["status"],"RUN_COMPLETED")
            with np.load(actual) as a,np.load(reference) as b:
                for key in a.files:
                    np.testing.assert_allclose(a[key],b[key],atol=1e-10,rtol=1e-10)
