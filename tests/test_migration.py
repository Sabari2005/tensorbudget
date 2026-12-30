import copy
import importlib.util
import tempfile
import unittest
from pathlib import Path

from tensorbudget.checkpoint import checkpoint_info, file_digest
from tensorbudget.common import BudgetError
from tensorbudget.execution import run
from tensorbudget.migration import migrate_checkpoint
from test_checkpoint import work, verified


@unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy required")
class MigrationTests(unittest.TestCase):
    def spec(self, kind, steps):
        w = work(kind, steps, 4)
        w["task"]["optimizer"] = {"kind":"adamw"}
        return w

    def _case(self, src, dst):
        import numpy as np
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            old,new,actual,reference = (root/name for name in ("old.npz","new.npz","actual.npz","reference.npz"))
            source, target = self.spec(src,5),self.spec(dst,12)
            self.assertEqual(run(verified(source),checkpoint=old)["status"],"RUN_COMPLETED")
            before=file_digest(old)
            report=migrate_checkpoint(old,source,target,new,"fp64")
            self.assertEqual(report["status"],"MIGRATED")
            self.assertEqual(report["state_tensor_count"],8)
            self.assertEqual(report["committed_updates"],5)
            self.assertEqual(file_digest(old),before)
            self.assertEqual(checkpoint_info(new)["runtime_identity"]["backend"],"torch_cpu" if dst=="torch_mlp" else "numpy_cpu")
            resumed=run(verified(target,resume=new),actual,resume=new)
            self.assertEqual(resumed["status"],"RUN_COMPLETED",resumed)
            self.assertEqual(resumed["result"]["session_updates"],7)
            self.assertEqual(run(verified(target),reference)["status"],"RUN_COMPLETED")
            with np.load(actual) as a,np.load(reference) as b:
                for k in a.files:
                    np.testing.assert_allclose(a[k],b[k],rtol=1e-10,atol=1e-10)

    @unittest.skipUnless(importlib.util.find_spec("torch"),"torch required")
    def test_numpy_to_torch(self):
        self._case("numpy_mlp","torch_mlp")

    @unittest.skipUnless(importlib.util.find_spec("torch"),"torch required")
    def test_torch_to_numpy(self):
        self._case("torch_mlp","numpy_mlp")

    def test_reject_semantic_precision_and_overwrite_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            source=self.spec("numpy_mlp",5)
            target=self.spec("numpy_mlp",12)
            original,dest=root/"old.npz",root/"new.npz"
            self.assertEqual(run(verified(source),checkpoint=original)["status"],"RUN_COMPLETED")
            changed=copy.deepcopy(target)
            changed["task"]["learning_rate"]=.2
            with self.assertRaisesRegex(BudgetError,"semantics"):
                migrate_checkpoint(original,source,changed,dest,"fp64")
            with self.assertRaises(BudgetError):
                migrate_checkpoint(original,source,target,dest,"fp32")
            with self.assertRaises(BudgetError):
                migrate_checkpoint(original,source,target,original,"fp64")
            self.assertFalse(dest.exists())
            migrate_checkpoint(original,source,target,dest,"fp64")
            with self.assertRaises(BudgetError):
                migrate_checkpoint(original,source,target,dest,"fp64")

    def test_tampered_state_rejected(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as folder:
            original,dest=Path(folder)/"old.npz",Path(folder)/"new.npz"
            source=self.spec("numpy_mlp",5)
            target=self.spec("numpy_mlp",12)
            self.assertEqual(run(verified(source),checkpoint=original)["status"],"RUN_COMPLETED")
            with np.load(original) as f:
                data={k:f[k] for k in f.files}
            data["exp_avg_w1"][0,0]+=1
            np.savez(original,**data)
            with self.assertRaises(BudgetError):
                migrate_checkpoint(original,source,target,dest,"fp64")
            self.assertFalse(dest.exists())
