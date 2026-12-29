import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tensorbudget.common import BudgetError, GIB, MIB
from tensorbudget.hardware import DeviceProfile
from tensorbudget.offload import plan_offload
from test_gguf import fixture


def profile(available=4*GIB,accelerators=()):
    return DeviceProfile("Linux","x86_64",4,4,8*GIB,available,None,None,available,accelerators)


def model():
    return {"fingerprint":{"header_sha256":"a"*64},"architecture":"llama","file_bytes":2*GIB,"model":{"block_count":4},"layer_tensor_span_bytes":{str(i):256*MIB for i in range(4)}}


def cpu(status="ESTIMATED",limit=4*GIB):
    return {"model_fingerprint":model()["fingerprint"],"budget_bytes":limit,"status":status,"reason":None,"estimate":{"kv_cache_bytes":128*MIB}}


class OffloadTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path=Path(self.temp.name)/"model.gguf"
        self.path.touch()

    def planned(self,host=4,gpu=1.1,device=None,p=None,host_limit=4*GIB,spec=None):
        with patch("tensorbudget.offload.inspect_gguf",return_value=spec or model()),patch("tensorbudget.offload.fit_gguf",return_value=cpu(limit=host_limit)):
            return plan_offload(self.path,32,8,host,gpu,device,p or profile())

    def test_suffix_placement(self):
        result=self.planned()
        self.assertEqual(result["status"],"ESTIMATE_ONLY")
        self.assertEqual(result["selected"]["gpu_layers"],2)
        self.assertEqual(result["selected"]["offloaded_weight_span_bytes"],512*MIB)
        self.assertEqual(result["device"]["kind"],"hypothetical")

    def test_host_staging_uncertain(self):
        result=self.planned(host=1.9,gpu=2,host_limit=int(1.9*GIB))
        self.assertEqual(result["status"],"HOST_LOAD_UNCERTAIN")

    def test_gpu_budget_infeasible(self):
        self.assertEqual(self.planned(gpu=.1)["status"],"INFEASIBLE")

    def test_detected_gpu_budget_cap(self):
        gpu={"kind":"nvidia","index":0,"name":"test","free_bytes":900*MIB}
        result=self.planned(gpu=8,device=0,p=profile(accelerators=(gpu,)))
        self.assertEqual(result["gpu_budget_bytes"],900*MIB)
        self.assertEqual(result["selected"]["gpu_layers"],1)

    def test_missing_gpu_rejected(self):
        with self.assertRaises(BudgetError):
            self.planned(device=0)

    def test_incomplete_blocks(self):
        m=model()
        del m["layer_tensor_span_bytes"]["3"]
        self.assertEqual(self.planned(spec=m)["status"],"UNCERTAIN")

    def test_actual_header_spans(self):
        fixture(self.path)
        result=plan_offload(self.path,32,8,2,1,profile=profile())
        self.assertEqual(result["status"],"UNCERTAIN")
