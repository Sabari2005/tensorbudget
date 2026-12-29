import copy
import json
import struct
import tempfile
import unittest
from pathlib import Path

from tensorbudget.common import BudgetError, GIB
from tensorbudget.estimate import decoder_parameters, kv_bytes, estimate
from tensorbudget.hardware import DeviceProfile
from tensorbudget.inspect import safetensors_metadata
from tensorbudget.planner import Planner, validate_plan
from tensorbudget.schema import Workload


def fixture(mode="train", budget=1):
    return {"schema_version":1,"model":{"kind":"numpy_mlp","input_dim":8,"hidden_dim":16,"classes":3},"task":{"mode":mode,"effective_batch":8,"steps":10},"dataset":{"samples":64,"validation_samples":32},"permitted":{"dtypes":["fp32","fp64"],"micro_batches":[1,2,3,4,8]},"budget":{"host_gib":budget,"headroom_gib":0.01}}


def profile(available=2*GIB):
    return DeviceProfile("Linux","x86_64",4,4,4*GIB,available,4*GIB,available,available,())


class CoreTests(unittest.TestCase):
    def test_schema_rejects_unknown(self):
        spec=fixture()
        spec["model"]["typo"]=8
        with self.assertRaises(BudgetError):
            Workload.parse(spec)

    def test_schema_rejects_bool(self):
        spec=fixture()
        spec["task"]["steps"]=True
        with self.assertRaises(BudgetError):
            Workload.parse(spec)

    def test_schema_rejects_nonfinite(self):
        spec=fixture()
        spec["budget"]["host_gib"]=float("nan")
        with self.assertRaises(BudgetError):
            Workload.parse(spec)

    def test_schema_rejects_bad_dtype(self):
        spec=fixture()
        spec["permitted"]["dtypes"]=["int4"]
        with self.assertRaises(BudgetError):
            Workload.parse(spec)

    def test_reproducible_plan(self):
        w=Workload.parse(fixture())
        a=Planner(profile()).plan(w).data
        b=Planner(profile()).plan(w).data
        self.assertEqual(a,b)
        validate_plan(a)

    def test_no_nondivisible_microbatch(self):
        plan=Planner(profile()).plan(Workload.parse(fixture())).data
        self.assertNotIn(3,[c["micro_batch"] for c in plan["candidates"]])
        for c in plan["candidates"]:
            self.assertEqual(c["micro_batch"]*c["accumulation_steps"],8)

    def test_small_budget(self):
        plan=Planner(profile()).plan(Workload.parse(fixture(budget=0.02))).data
        self.assertEqual(plan["status"],"INFEASIBLE")
        self.assertIsNone(plan["selected"])

    def test_effective_availability(self):
        plan=Planner(profile(available=20<<20)).plan(Workload.parse(fixture())).data
        self.assertEqual(plan["status"],"INFEASIBLE")

    def test_unknown_availability(self):
        plan=Planner(profile(available=None)).plan(Workload.parse(fixture())).data
        self.assertEqual(plan["status"],"UNCERTAIN")

    def test_tampered_plan(self):
        plan=Planner(profile()).plan(Workload.parse(fixture())).data
        plan["selected"]="invalid"
        with self.assertRaises(BudgetError):
            validate_plan(plan)

    def test_dtype_memory(self):
        w=Workload.parse(fixture())
        self.assertLess(estimate(w,"fp32",8)["model_bytes"],estimate(w,"fp64",8)["model_bytes"])

    def test_training_has_backward(self):
        w=Workload.parse(fixture())
        self.assertIn("backward",estimate(w,"fp32",8)["phases"])

    def test_inference_no_backward(self):
        w=Workload.parse(fixture("inference"))
        self.assertNotIn("backward",estimate(w,"fp32",8)["phases"])

    def test_gqa_cache(self):
        model={"hidden_size":128,"attention_heads":8,"kv_heads":2,"layers":4}
        self.assertEqual(kv_bytes(model,2,32,"fp16"),32768)

    def test_decoder_parameters_tied(self):
        model={"layers":2,"hidden_size":64,"intermediate_size":128,"attention_heads":4,"kv_heads":2,"vocab_size":1000,"tied_embeddings":True}
        self.assertGreater(decoder_parameters(model),64000)
        untied={**model,"tied_embeddings":False}
        self.assertEqual(decoder_parameters(untied)-decoder_parameters(model),64000)

    def test_safe_tensor_reader(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"weights.safetensors"
            header=json.dumps({"x":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]}}).encode()
            p.write_bytes(struct.pack("<Q",len(header))+header+bytes(24))
            info=safetensors_metadata(p)
            self.assertEqual(info["stored_elements"],6)
            self.assertEqual(info["tensor_bytes"],24)

    def test_safe_tensor_invalid_offset(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"weights.safetensors"
            header=json.dumps({"x":{"dtype":"F32","shape":[2,3],"data_offsets":[0,25]}}).encode()
            p.write_bytes(struct.pack("<Q",len(header))+header+bytes(24))
            with self.assertRaises(BudgetError):
                safetensors_metadata(p)

    def test_fingerprint_ignores_available(self):
        self.assertEqual(profile(GIB).fingerprint(),profile(2*GIB).fingerprint())


if __name__=="__main__":
    unittest.main()
