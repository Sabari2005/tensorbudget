import copy
import importlib.util
import tempfile
import unittest
from pathlib import Path

from tensorbudget.common import BudgetError
from tensorbudget.execution import probe, run, _run_worker
from tensorbudget.hardware import DeviceProfile
from tensorbudget.planner import Planner
from tensorbudget.schema import Workload
from test_core import fixture


@unittest.skipUnless(importlib.util.find_spec("numpy"),"numpy unavailable")
class ExecutionTests(unittest.TestCase):
    def spec(self):
        w=fixture()
        w["task"]["steps"]=100
        w["task"]["learning_rate"]=0.15
        w["budget"]["host_gib"]=0.5
        return w

    def plan(self, spec):
        return Planner(DeviceProfile.detect()).plan(Workload.parse(spec)).data

    def test_training_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan=probe(self.plan(self.spec()))
            self.assertEqual(plan["status"],"PROBE_PASSED")
            destination=Path(tmp)/"model.npz"
            result=run(plan,destination)
            self.assertEqual(result["status"],"RUN_COMPLETED")
            self.assertEqual(result["result"]["committed_updates"],100)
            self.assertEqual(result["result"]["training_samples_processed"],800)
            self.assertTrue(destination.is_file())
            self.assertLess(result["result"]["validation_after"]["loss"],result["result"]["validation_before"]["loss"])
            infer=self.spec()
            infer["task"]["mode"]="inference"
            infer["model"]["weights"]=str(destination)
            verified=probe(self.plan(infer))
            self.assertEqual(verified["status"],"PROBE_PASSED")
            self.assertEqual(run(verified)["status"],"RUN_COMPLETED")

    def test_run_requires_probe(self):
        with self.assertRaises(BudgetError):
            run(self.plan(self.spec()))

    def test_timeout(self):
        plan=self.plan(self.spec())
        candidate=plan["candidates"][0]
        result=_run_worker(plan["workload"],candidate,False,0.001,plan["effective_budget_bytes"])
        self.assertEqual(result["status"],"TIMEOUT")

    def test_memory_limit(self):
        plan=self.plan(self.spec())
        candidate=plan["candidates"][0]
        result=_run_worker(plan["workload"],candidate,False,5,1)
        self.assertEqual(result["status"],"BUDGET_EXCEEDED")

    def test_real_dataset_and_changed_input(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"dataset.npz"
            spec=self.spec()
            rng=np.random.default_rng(5)
            x=rng.normal(size=(64,8)).astype(np.float32)
            vx=rng.normal(size=(32,8)).astype(np.float32)
            y=(x[:,0]>0).astype(np.int64)
            vy=(vx[:,0]>0).astype(np.int64)
            np.savez(p,train_x=x,train_y=y,val_x=vx,val_y=vy)
            spec["dataset"]["path"]=str(p)
            verified=probe(self.plan(spec))
            self.assertEqual(verified["status"],"PROBE_PASSED")
            self.assertEqual(run(verified)["status"],"RUN_COMPLETED")
            np.savez(p,train_x=x+1,train_y=y,val_x=vx,val_y=vy)
            with self.assertRaises(BudgetError):
                run(verified)

    def test_invalid_dataset(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"dataset.npz"
            np.savez(p,wrong=np.zeros(3))
            spec=self.spec()
            spec["dataset"]["path"]=str(p)
            verified=probe(self.plan(spec))
            self.assertEqual(verified["status"],"PROBE_FAILED")
            self.assertEqual(verified["observations"][0]["status"],"ERROR")

    def test_training_microbatch_equivalence(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            paths=[]
            for batch in (1,8):
                spec=self.spec()
                spec["permitted"]={"dtypes":["fp64"],"micro_batches":[batch]}
                path=Path(tmp)/f"model{batch}.npz"
                v=probe(self.plan(spec))
                self.assertEqual(v["status"],"PROBE_PASSED")
                self.assertEqual(run(v,path)["status"],"RUN_COMPLETED")
                paths.append(path)
            with np.load(paths[0]) as a,np.load(paths[1]) as b:
                self.assertTrue(all(np.allclose(a[k],b[k],rtol=1e-10,atol=1e-10) for k in a.files))


if __name__=="__main__":
    unittest.main()
