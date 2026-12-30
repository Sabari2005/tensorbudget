import itertools
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tensorbudget.common import BudgetError, GIB, MIB
from tensorbudget.multidevice import _placement, plan_multi_offload
from test_offload import model, cpu, profile


class MultiDeviceTests(unittest.TestCase):
    def test_exact_against_permutations(self):
        rng=random.Random(42)
        for _ in range(80):
            weights=[rng.randint(1,20) for _ in range(8)]
            caps=[rng.randint(1,50) for _ in range(5)]
            best=0
            for order in itertools.permutations(caps):
                n=0
                for cap in order:
                    while n<len(weights) and weights[-n-1]<=cap:
                        cap-=weights[-n-1]
                        n+=1
                best=max(best,n)
            (actual,chain),states=_placement(weights,caps)
            self.assertEqual(actual,best)
            self.assertEqual(sum(b-a for _,a,b in chain),actual)
            self.assertLessEqual(states,32)

    def plan(self,gpus,p=None,limit=4*GIB):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"m.gguf"
            path.touch()
            with patch("tensorbudget.multidevice.inspect_gguf",return_value=model()),patch("tensorbudget.multidevice.fit_gguf",return_value=cpu(limit=limit)):
                return plan_multi_offload(path,32,8,4,gpus,p or profile())

    def test_combined_capacity_and_contiguity(self):
        out=self.plan([{"gib":1.1},{"gib":1.1}])
        self.assertEqual(out["status"],"ESTIMATE_ONLY")
        self.assertEqual(out["gpu_layers"],4)
        self.assertEqual(out["host_layers"],0)
        self.assertEqual(out["active_devices"],2)
        self.assertEqual([(x["first_layer"],x["last_layer_exclusive"]) for x in out["placement"]],[(0,2),(2,4)])
        for segment in out["placement"]:
            self.assertLessEqual(segment["estimated_bytes"],segment["budget_bytes"])

    def test_prefers_fewer_active_devices(self):
        out=self.plan([{"gib":2},{"gib":1.1}])
        self.assertEqual(out["active_devices"],1)
        self.assertEqual(out["gpu_layers"],4)

    def test_detected_gpu_caps_and_duplicates(self):
        p=profile(accelerators=({"kind":"nvidia","index":0,"name":"sim","free_bytes":900*MIB},{"kind":"nvidia","index":1,"name":"sim2","free_bytes":900*MIB}))
        out=self.plan([{"gib":8,"index":0},{"gib":8,"index":1}],p)
        self.assertEqual(out["gpu_layers"],2)
        self.assertTrue(all(s["budget_bytes"]==900*MIB for s in out["placement"]))
        with self.assertRaises(BudgetError):
            self.plan([{"gib":1,"index":0},{"gib":1,"index":0}],p)
        with self.assertRaises(BudgetError):
            self.plan([{"gib":1,"index":0},{"gib":1}],p)

    def test_uncertain_host_staging(self):
        self.assertEqual(self.plan([{"gib":2}],limit=int(1.9*GIB))["status"],"HOST_LOAD_UNCERTAIN")

    def test_infeasible(self):
        self.assertEqual(self.plan([{"gib":.1},{"gib":.2}])["status"],"INFEASIBLE")
