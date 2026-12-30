import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tensorbudget.common import BudgetError, GIB, MIB
from tensorbudget.execution import probe, run
from tensorbudget.hardware import DeviceProfile
from tensorbudget.nvidia import assess_cuda, gpu_environment, parse_process_memory
from tensorbudget.offload import plan_offload, probe_offload
from tensorbudget.planner import Planner
from tensorbudget.schema import Workload
from test_torch import spec
from test_offload import model, cpu, profile

UUID="GPU-12345678-1234-1234-1234-123456789abc"


def cuda_spec():
    w=spec()
    w["model"].update(device="cuda",gpu_index=0)
    w["budget"].update(gpu_gib=2,gpu_headroom_gib=.25)
    return w


def gpu_profile(free=3*GIB):
    return profile(accelerators=({"kind":"nvidia","index":0,"uuid":UUID,"name":"simulated","free_bytes":free},))


class CudaPolicyTests(unittest.TestCase):
    def test_no_gpu_never_falls_back(self):
        w=Workload.parse(cuda_spec())
        p=Planner(profile()).plan(w).data
        self.assertEqual(p["status"],"UNCERTAIN")
        self.assertIsNone(p["selected"])

    def test_requires_explicit_gpu_budget_and_index(self):
        w=cuda_spec()
        del w["budget"]["gpu_gib"]
        with self.assertRaises(BudgetError):
            Workload.parse(w)
        w=cuda_spec()
        del w["model"]["gpu_index"]
        with self.assertRaises(BudgetError):
            Workload.parse(w)

    def test_dual_budget_admission(self):
        w=Workload.parse(cuda_spec())
        allowed=Planner(gpu_profile()).plan(w).data
        self.assertEqual(allowed["status"],"ESTIMATED")
        self.assertEqual(allowed["runtime_identity"]["gpu_uuid"],UUID)
        self.assertEqual(allowed["candidates"][0]["gpu_budget_bytes"],int(1.75*GIB))
        refused=Planner(gpu_profile(400*MIB)).plan(w).data
        self.assertEqual(refused["status"],"INFEASIBLE")

    def test_process_memory_and_evidence(self):
        raw=f"42, {UUID}, 300\n43, {UUID}, 900\n42, GPU-00000000-0000-0000-0000-000000000000, 800\n"
        self.assertEqual(parse_process_memory(raw,42,UUID),300*MIB)
        t={"peak_allocated_bytes":20*MIB,"peak_reserved_bytes":30*MIB,"sampled_process_vram_bytes":40*MIB}
        self.assertEqual(assess_cuda({"status":"PASSED","device_telemetry":t},100*MIB,0,0)["status"],"PASSED")
        self.assertEqual(assess_cuda({"status":"PASSED","device_telemetry":t},35*MIB,0,0)["status"],"BUDGET_EXCEEDED")
        self.assertEqual(assess_cuda({"status":"PASSED"},100*MIB,0,0)["status"],"UNVERIFIED")

    def test_visible_device_restrictions(self):
        with patch.dict(os.environ,{"CUDA_VISIBLE_DEVICES":"0"}):
            with self.assertRaises(BudgetError):
                gpu_environment(UUID)
        with patch.dict(os.environ,{"CUDA_VISIBLE_DEVICES":UUID}):
            self.assertEqual(gpu_environment(UUID)["CUDA_VISIBLE_DEVICES"],UUID)

    def test_offload_probe_requires_explicit_log_and_vram(self):
        p=gpu_profile()
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"model.gguf"
            path.touch()
            with patch("tensorbudget.offload.inspect_gguf",return_value=model()),patch("tensorbudget.offload.fit_gguf",return_value=cpu()),patch("tensorbudget.offload.DeviceProfile.detect",return_value=p),patch("tensorbudget.offload.shutil.which",return_value="/bin/true"):
                plan=plan_offload(path,32,8,4,2,0,p)
                layers=plan["selected"]["gpu_layers"]
                raw=json.dumps([{"n_prompt":32,"n_gen":8,"n_gpu_layers":layers,"type_k":"f16","type_v":"f16","avg_ts":10}]).encode()
                evidence={"status":None,"memory_measurement":"child_peak_rss","gpu_samples":2,"sampled_peak_vram_bytes":100*MIB,"reported_offloaded_layers":[layers]}
                with patch("tensorbudget.offload._execute",return_value=(evidence,raw)):
                    self.assertEqual(probe_offload(plan,"llama-bench")["status"],"PROBE_PASSED")
                evidence={**evidence,"reported_offloaded_layers":[],"status":None}
                with patch("tensorbudget.offload._execute",return_value=(evidence,raw)):
                    self.assertEqual(probe_offload(plan,"llama-bench")["status"],"UNVERIFIED")

    @unittest.skipUnless(os.environ.get("TENSORBUDGET_CUDA_TESTS")=="1" and importlib.util.find_spec("torch"),"explicit CUDA hardware test")
    def test_native_cuda_train(self):
        import torch
        self.assertTrue(torch.cuda.is_available())
        w=cuda_spec()
        w["model"]["gpu_index"]=int(os.environ.get("TENSORBUDGET_GPU_INDEX","0"))
        plan=probe(Planner(DeviceProfile.detect()).plan(Workload.parse(w)).data)
        self.assertEqual(plan["status"],"PROBE_PASSED",plan)
        result=run(plan)
        self.assertEqual(result["status"],"RUN_COMPLETED",result)
        self.assertEqual(result["result"]["backend"],"torch_cuda")
