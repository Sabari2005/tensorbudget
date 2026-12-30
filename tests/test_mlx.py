import copy
import importlib.util
import os
import tempfile
import unittest
from pathlib import Path

from tensorbudget.common import BudgetError
from tensorbudget.execution import probe,run
from tensorbudget.hardware import DeviceProfile
from tensorbudget.migration import migrate_checkpoint
from tensorbudget.planner import Planner
from tensorbudget.schema import Workload
from test_checkpoint import work


def spec(steps=12):
    w=work("numpy_mlp",steps,4)
    w["model"].update(kind="mlx_mlp",device="cpu")
    w["budget"]["mlx_gib"]=.5
    w["permitted"]["dtypes"]=["fp32"]
    w["task"]["optimizer"]={"kind":"adamw"}
    return w


def verified(w,resume=None):
    return probe(Planner(DeviceProfile.detect()).plan(Workload.parse(w)).data,resume=resume)


class MlxPlanningTests(unittest.TestCase):
    def test_schema_and_estimate(self):
        w=spec()
        plan=Planner(DeviceProfile.detect()).plan(Workload.parse(w)).data
        self.assertEqual(plan["status"],"ESTIMATED")
        self.assertEqual(plan["runtime_identity"]["backend"],"mlx_cpu")
        self.assertIn("mlx_peak_bytes",plan["candidates"][0]["estimate"])
        w["permitted"]["dtypes"]=["fp64"]
        with self.assertRaises(BudgetError):
            Workload.parse(w)

    def test_metal_requires_apple_silicon(self):
        from test_core import profile
        w=spec()
        w["model"]["device"]="metal"
        p=Planner(profile()).plan(Workload.parse(w)).data
        self.assertEqual(p["status"],"UNCERTAIN")
        self.assertIsNone(p["selected"])


@unittest.skipUnless(importlib.util.find_spec("mlx") and importlib.util.find_spec("numpy"),"MLX runtime required")
class MlxIntegrationTests(unittest.TestCase):
    def test_actual_training_and_resume(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            state,actual,reference=(folder/n for n in ("state.npz","actual.npz","reference.npz"))
            w=spec(5)
            self.assertEqual(run(verified(w),checkpoint=state)["status"],"RUN_COMPLETED")
            w=spec(12)
            w["permitted"]["micro_batches"]=[8]
            r=run(verified(w,resume=state),actual,resume=state)
            self.assertEqual(r["status"],"RUN_COMPLETED",r)
            self.assertEqual(r["result"]["session_updates"],7)
            self.assertGreater(r["result"]["mlx_peak_memory_bytes"],0)
            self.assertEqual(run(verified(w),reference)["status"],"RUN_COMPLETED")
            with np.load(actual) as a,np.load(reference) as b:
                for k in a.files:
                    np.testing.assert_allclose(a[k],b[k],atol=5e-6,rtol=5e-6)

    def test_numpy_migration(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            state,migrated,actual,reference=(root/n for n in ("state.npz","migrated.npz","actual.npz","reference.npz"))
            target=spec()
            source=spec(5)
            source["model"]={"kind":"numpy_mlp",**{k:v for k,v in source["model"].items() if k not in ("kind","device")}}
            del source["budget"]["mlx_gib"]
            self.assertEqual(run(verified(source),checkpoint=state)["status"],"RUN_COMPLETED")
            self.assertEqual(migrate_checkpoint(state,source,target,migrated,"fp32")["status"],"MIGRATED")
            r=run(verified(target,resume=migrated),actual,resume=migrated)
            self.assertEqual(r["status"],"RUN_COMPLETED",r)
            self.assertEqual(run(verified(target),reference)["status"],"RUN_COMPLETED")
            with np.load(actual) as a,np.load(reference) as b:
                for k in a.files:
                    np.testing.assert_allclose(a[k],b[k],atol=2e-5,rtol=2e-5)


@unittest.skipUnless(os.environ.get("TENSORBUDGET_METAL_TESTS")=="1","explicit Apple Metal hardware test")
class MetalHardwareTests(unittest.TestCase):
    def test_native_metal_training(self):
        import mlx.core as mx
        profile=DeviceProfile.detect()
        self.assertEqual((profile.os,profile.architecture),("Darwin","arm64"))
        self.assertTrue(mx.is_available(mx.gpu))
        w=spec(4)
        w["model"]["device"]="metal"
        plan=verified(w)
        self.assertEqual(plan["status"],"PROBE_PASSED",plan)
        report=run(plan)
        self.assertEqual(report["status"],"RUN_COMPLETED",report)
        self.assertEqual(report["result"]["backend"],"mlx_metal")
        self.assertGreater(report["result"]["mlx_peak_memory_bytes"],0)
