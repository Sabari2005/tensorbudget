import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tensorbudget.checkpoint import checkpoint_info, checkpoint_output, file_digest, save_checkpoint
from tensorbudget.common import BudgetError
from tensorbudget.execution import probe, run
from tensorbudget.hardware import DeviceProfile
from tensorbudget.planner import Planner
from tensorbudget.schema import Workload
from tensorbudget.runtime_identity import numpy_runtime_identity
from test_core import fixture


def work(kind="numpy_mlp",steps=12,micro=4):
    w=fixture(budget=1.5)
    w["model"]["kind"]=kind
    if kind=="torch_mlp":
        w["model"]["device"]="cpu"
    w["task"]["steps"]=steps
    w["permitted"]={"dtypes":["fp64"],"micro_batches":[micro]}
    w["budget"].update(probe_seconds=60,run_seconds=90)
    return w


def verified(w,resume=None):
    return probe(Planner(DeviceProfile.detect()).plan(Workload.parse(w)).data,resume=resume)


@unittest.skipUnless(importlib.util.find_spec("numpy"),"numpy required")
class CheckpointTests(unittest.TestCase):
    def _exercise(self,kind):
        import numpy as np
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            checkpoint=root/"state.npz"
            first=run(verified(work(kind,steps=5,micro=1)),checkpoint=checkpoint,checkpoint_every=2)
            self.assertEqual(first["status"],"RUN_COMPLETED",first)
            self.assertEqual(first["result"]["committed_updates"],5)
            self.assertTrue(checkpoint.exists())
            self.assertEqual(checkpoint_info(checkpoint)["completed_updates"],5)
            before=file_digest(checkpoint)
            plan=verified(work(kind,steps=12,micro=8),resume=checkpoint)
            self.assertEqual(plan["status"],"PROBE_PASSED",plan)
            self.assertEqual(before,file_digest(checkpoint))
            with self.assertRaises(BudgetError):
                run(plan)
            resumed=root/"resumed.npz"
            result=run(plan,resumed,checkpoint=checkpoint,checkpoint_every=3,resume=checkpoint)
            self.assertEqual(result["status"],"RUN_COMPLETED",result)
            self.assertEqual(result["result"]["resumed_from_step"],5)
            self.assertEqual(result["result"]["session_updates"],7)
            self.assertEqual(result["result"]["training_samples_processed"],96)
            self.assertNotEqual(file_digest(checkpoint),before)
            self.assertEqual(checkpoint_info(checkpoint)["completed_updates"],12)
            self.assertFalse(checkpoint.with_name("state.npz.lock").exists())
            full=root/"full.npz"
            self.assertEqual(run(verified(work(kind,steps=12,micro=8)),full)["status"],"RUN_COMPLETED")
            with np.load(resumed) as a,np.load(full) as b:
                for k in a.files:
                    np.testing.assert_allclose(a[k],b[k],rtol=1e-10,atol=1e-10)

    def test_numpy_resume_microbatch_change(self):
        self._exercise("numpy_mlp")

    @unittest.skipUnless(importlib.util.find_spec("torch"),"torch required")
    def test_torch_resume_microbatch_change(self):
        self._exercise("torch_mlp")

    def test_corrupt_and_mismatched_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"state.npz"
            self.assertEqual(run(verified(work(steps=3)),checkpoint=path)["status"],"RUN_COMPLETED")
            v=verified(work(steps=7),resume=path)
            self.assertEqual(v["status"],"PROBE_PASSED")
            changed=work(steps=7)
            changed["task"]["learning_rate"]=0.2
            self.assertEqual(verified(changed,resume=path)["status"],"PROBE_FAILED")
            self.assertEqual(verified(work(steps=3),resume=path)["status"],"PROBE_FAILED")
            with path.open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(BudgetError,"does not match probe"):
                run(v,resume=path)

    def test_failure_after_committed_checkpoint(self):
        from tensorbudget.worker import execute
        from tensorbudget.checkpoint import maybe_checkpoint
        import numpy as np
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            path=root/"state.npz"
            request={"workload":Workload.parse(work(steps=9)).data,"candidate":{"dtype":"fp64","micro_batch":4},"probe":False,"checkpoint":str(path),"checkpoint_every":1,"input_fingerprints":{},"runtime_identity":numpy_runtime_identity()}
            def interrupt(*args):
                maybe_checkpoint(*args)
                raise RuntimeError("injected interruption after a committed checkpoint")
            with patch("tensorbudget.worker.maybe_checkpoint",side_effect=interrupt):
                with self.assertRaisesRegex(RuntimeError,"injected interruption"):
                    execute(request,root)
            self.assertEqual(checkpoint_info(path)["completed_updates"],1)
            resumed=root/"resumed.npz"
            complete=root/"complete.npz"
            self.assertEqual(run(verified(work(steps=9),resume=path),resumed,resume=path)["status"],"RUN_COMPLETED")
            self.assertEqual(run(verified(work(steps=9)),complete)["status"],"RUN_COMPLETED")
            with np.load(resumed) as a,np.load(complete) as b:
                for key in a.files:
                    np.testing.assert_allclose(a[key],b[key],rtol=1e-10,atol=1e-10)

    def test_parameter_tampering_detected_during_fresh_probe(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"state.npz"
            self.assertEqual(run(verified(work(steps=3)),checkpoint=path)["status"],"RUN_COMPLETED")
            with np.load(path,allow_pickle=False) as archive:
                arrays={k:archive[k] for k in archive.files}
            arrays["w1"][0,0]+=1
            np.savez(path,**arrays)
            plan=verified(work(steps=7),resume=path)
            self.assertEqual(plan["status"],"PROBE_FAILED")
            self.assertIn("parameter digest mismatch",plan["observations"][0]["reason"])

    def test_existing_checkpoint_and_lock(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"state.npz"
            path.write_bytes(b"existing")
            with self.assertRaises(BudgetError):
                with checkpoint_output(path,None,work(),None):
                    pass
            self.assertEqual(path.read_bytes(),b"existing")
            lock=path.with_name("state.npz.lock")
            lock.write_text("busy")
            with self.assertRaisesRegex(BudgetError,"locked"):
                with checkpoint_output(path,path,work(),None):
                    pass
            self.assertTrue(lock.exists())

    def test_atomic_replace_failure_preserves_old_checkpoint(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"state.npz"
            request={"workload":Workload.parse(work()).data,"candidate":{"dtype":"fp64"}}
            arrays=[np.zeros((8,16)),np.zeros(16),np.zeros((16,3)),np.zeros(3)]
            rng=np.random.default_rng(44)
            metrics={"loss":1.0,"accuracy":0.5,"samples":32}
            save_checkpoint(np,path,request,arrays,rng,1,metrics)
            before=file_digest(path)
            with patch("tensorbudget.checkpoint.os.replace",side_effect=OSError("injected failure")):
                with self.assertRaises(OSError):
                    save_checkpoint(np,path,request,arrays,rng,2,metrics)
            self.assertEqual(file_digest(path),before)
            self.assertEqual(list(Path(d).iterdir()),[path])


if __name__=="__main__":
    unittest.main()
