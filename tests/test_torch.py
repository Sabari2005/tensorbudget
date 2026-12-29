import importlib.util
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from tensorbudget.common import BudgetError, MIB
from tensorbudget.execution import _fresh, _run_worker, probe, run
from tensorbudget.estimate import estimate
from tensorbudget.hardware import DeviceProfile
from tensorbudget.phase import PhaseProfiler
from tensorbudget.planner import Planner, seal
from tensorbudget.schema import Workload
from test_core import fixture, profile


def spec(mode="train",micro=4):
    w = fixture(mode,budget=1.5)
    w["model"].update(kind="torch_mlp",device="cpu")
    w["task"].update(steps=16,learning_rate=0.15)
    w["budget"].update(probe_seconds=60,run_seconds=90)
    w["permitted"]={"dtypes":["fp64"],"micro_batches":[micro]}
    return w


class TorchPlanningTests(unittest.TestCase):
    def test_cpu_schema(self):
        w = Workload.parse(spec())
        self.assertEqual(w.data["model"]["device"],"cpu")

    def test_cuda_not_silently_fallback(self):
        w = spec()
        w["model"]["device"]="cuda:0"
        with self.assertRaises(BudgetError):
            Workload.parse(w)

    def test_estimate_and_phase_costs(self):
        work = Workload.parse(spec())
        e = estimate(work,"fp64",4)
        self.assertEqual(e["executability"],"torch_cpu")
        self.assertGreaterEqual(e["peak_bytes"],512*MIB)
        self.assertEqual(set(e["phases"]),{"load","forward","backward","optimizer","evaluation","export","checkpoint"})
        self.assertEqual(e["peak_bytes"],max(e["phases"].values()))

    def test_inference_phases(self):
        e = estimate(Workload.parse(spec("inference")),"fp64",4)
        self.assertNotIn("backward",e["phases"])
        self.assertNotIn("optimizer",e["phases"])

    def test_budget_filtered(self):
        self.assertEqual(Planner(profile(128*MIB)).plan(Workload.parse(spec())).data["status"],"INFEASIBLE")

    def test_runtime_identity(self):
        plan = Planner(DeviceProfile.detect()).plan(Workload.parse(spec())).data
        self.assertEqual(plan["runtime_identity"]["backend"],"torch_cpu")
        changed = seal({**plan,"runtime_identity":{**plan["runtime_identity"],"torch":"different"}})
        with self.assertRaisesRegex(BudgetError,"runtime environment changed"):
            _fresh(changed)

    def test_missing_runtime_explicit(self):
        fake = {"backend":"torch_cpu","torch":None,"numpy":None,"python":"test","implementation":"cpython"}
        with patch("tensorbudget.planner.torch_runtime_identity",return_value=fake):
            plan = Planner(DeviceProfile.detect()).plan(Workload.parse(spec())).data
            with self.assertRaisesRegex(BudgetError,"PyTorch is not installed"):
                probe(plan)

    def test_budget_or_timeout_failure(self):
        plan = Planner(profile()).plan(Workload.parse(spec())).data
        candidate = plan["candidates"][0]
        self.assertEqual(_run_worker(plan["workload"],candidate,False,0.001,2**30)["status"],"TIMEOUT")
        self.assertEqual(_run_worker(plan["workload"],candidate,False,5,1)["status"],"BUDGET_EXCEEDED")

    def test_phase_samples(self):
        with patch("tensorbudget.phase._rss",return_value=12345):
            with PhaseProfiler(interval=.001) as phases:
                with phases.measure("forward"):
                    time.sleep(.005)
                with phases.measure("forward"):
                    time.sleep(.005)
                with phases.measure("backward"):
                    pass
            records = phases.evidence()
        self.assertEqual(records["forward"]["calls"],2)
        self.assertGreaterEqual(records["forward"]["samples"],4)
        self.assertEqual(records["backward"]["sampled_peak_rss_bytes"],12345)
        self.assertGreater(records["forward"]["seconds"],0)

    def test_allocator_error_not_passed(self):
        from tensorbudget.torch_backend import execute
        with patch("tensorbudget.torch_backend._execute",side_effect=RuntimeError("DefaultCPUAllocator: can't allocate memory")):
            with self.assertRaises(MemoryError):
                execute({},Path("."))

    def test_nonallocation_error_not_oom(self):
        from tensorbudget.torch_backend import execute
        with patch("tensorbudget.torch_backend._execute",side_effect=RuntimeError("dimension mismatch")):
            with self.assertRaises(RuntimeError):
                execute({},Path("."))


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("numpy"),"install tensorbudget[torch] for runtime tests")
class TorchIntegrationTests(unittest.TestCase):
    def verified(self,w):
        plan = Planner(DeviceProfile.detect()).plan(Workload.parse(w)).data
        v = probe(plan)
        self.assertEqual(v["status"],"PROBE_PASSED",v)
        return v

    def execute(self,w,path=None):
        report=run(self.verified(w),path)
        self.assertEqual(report["status"],"RUN_COMPLETED",report)
        return report["result"]

    def test_training_phase_evidence_and_artifact_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp)/"trained.npz"
            result = self.execute(spec(),artifact)
            self.assertEqual(result["backend"],"torch_cpu")
            self.assertEqual(result["committed_updates"],16)
            self.assertEqual(result["training_samples_processed"],128)
            self.assertEqual(result["phases"]["forward"]["calls"],32)
            self.assertEqual(result["phases"]["backward"]["calls"],32)
            self.assertEqual(result["phases"]["optimizer"]["calls"],16)
            self.assertGreater(result["peak_rss_bytes"],0)
            self.assertLess(result["validation_after"]["loss"],result["validation_before"]["loss"])
            self.assertTrue(artifact.is_file())
            self.assertTrue(result["artifact_sha256"])
            inference = spec("inference")
            inference["model"]["weights"]=str(artifact)
            observed = self.execute(inference)
            self.assertEqual(observed["committed_updates"],0)
            self.assertNotIn("backward",observed["phases"])
            self.assertAlmostEqual(observed["validation_after"]["loss"],result["validation_after"]["loss"],places=10)

    def test_microbatch_and_numpy_equivalence(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for name,micro,kind in (("torch1",1,"torch_mlp"),("torch8",8,"torch_mlp"),("numpy8",8,"numpy_mlp")):
                w = spec(micro=micro)
                if kind=="numpy_mlp":
                    w["model"]["kind"]=kind
                    del w["model"]["device"]
                path = Path(tmp)/(name+".npz")
                self.execute(w,path)
                paths.append(path)
            with np.load(paths[0]) as a,np.load(paths[1]) as b,np.load(paths[2]) as c:
                for key in a.files:
                    np.testing.assert_allclose(a[key],b[key],rtol=1e-10,atol=1e-10)
                    np.testing.assert_allclose(a[key],c[key],rtol=1e-10,atol=1e-10)

    def test_invalid_local_dataset_fails(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"bad.npz"
            np.savez(path,bad=np.ones(4))
            w = spec()
            w["dataset"]["path"]=str(path)
            v = probe(Planner(DeviceProfile.detect()).plan(Workload.parse(w)).data)
            self.assertEqual(v["status"],"PROBE_FAILED")
            self.assertEqual(v["observations"][0]["status"],"ERROR")


if __name__=="__main__":
    unittest.main()
