import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

from tensorbudget.common import BudgetError, GIB, MIB
from tensorbudget.gguf import inspect_gguf
from tensorbudget.gguf_runtime import _execute, _parse_result, fit_gguf, probe_gguf
from tensorbudget.hardware import DeviceProfile
from tensorbudget.inspect import inspect_model


def pack(fmt,*values):
    return struct.pack("<"+fmt,*values)


def string(s):
    s = s.encode()
    return pack("Q",len(s))+s


def fixture(path, architecture="llama", context=2048, split=1, offset=0, version=3, payload=128, duplicate=False):
    fields = [
        ("general.architecture",8,string(architecture)),
        ("general.alignment",4,pack("I",32)),
        ("split.count",4,pack("I",split)),
        (architecture+".context_length",4,pack("I",context)),
        (architecture+".block_count",4,pack("I",4)),
        (architecture+".embedding_length",4,pack("I",128)),
        (architecture+".attention.head_count",4,pack("I",8)),
        (architecture+".attention.head_count_kv",4,pack("I",2)),
        ("tokenizer.ggml.tokens",9,pack("IQ",8,2)+string("a")+string("b")),
    ]
    if duplicate:
        fields.append(fields[0])
    buf = b"GGUF"+pack("IQQ",version,1,len(fields))
    for key,kind,value in fields:
        buf += string(key)+pack("I",kind)+value
    buf += string("blk.0.weight")+pack("IQQIQ",2,8,4,0,offset)
    buf += bytes((-len(buf))%32)
    path.write_bytes(buf+bytes(payload))
    return path


class GGUFCases(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)/"test.gguf"
        self.profile = DeviceProfile("Linux","x86_64",4,4,8*GIB,4*GIB,None,None,4*GIB,())

    def test_metadata_only(self):
        info = inspect_model(fixture(self.path))
        self.assertEqual(info["format"],"gguf")
        self.assertEqual(info["tensor_count"],1)
        self.assertEqual(info["stored_elements"],32)
        self.assertEqual(info["tensor_bytes"],128)
        self.assertEqual(len(info["fingerprint"]["header_sha256"]),64)

    def test_v2(self):
        self.assertEqual(inspect_gguf(fixture(self.path,version=2))["version"],2)

    def test_bad_version(self):
        with self.assertRaises(BudgetError):
            inspect_gguf(fixture(self.path,version=1))

    def test_duplicate_key(self):
        with self.assertRaises(BudgetError):
            inspect_gguf(fixture(self.path,duplicate=True))

    def test_bad_offset(self):
        with self.assertRaises(BudgetError):
            inspect_gguf(fixture(self.path,offset=1))

    def test_short_payload(self):
        with self.assertRaises(BudgetError):
            inspect_gguf(fixture(self.path,payload=64))

    def test_truncated_header(self):
        self.path.write_bytes(b"GGUF"+pack("IQQ",3,1,1))
        with self.assertRaises(BudgetError):
            inspect_gguf(self.path)

    def test_fit(self):
        plan = fit_gguf(fixture(self.path),32,8,1,self.profile)
        self.assertEqual(plan["status"],"ESTIMATED")
        self.assertEqual(plan["estimate"]["kv_cache_bytes"],2*4*2*32*256)
        self.assertEqual(plan["execution"]["gpu_layers"],0)

    def test_context_overflow(self):
        self.assertEqual(fit_gguf(fixture(self.path),2048,1,1,self.profile)["status"],"INFEASIBLE")

    def test_budget_overflow(self):
        self.assertEqual(fit_gguf(fixture(self.path),32,8,0.01,self.profile)["status"],"INFEASIBLE")

    def test_available_budget(self):
        plan = fit_gguf(fixture(self.path),32,8,100,self.profile)
        self.assertEqual(plan["budget_bytes"],4*GIB)

    def test_unknown_architecture(self):
        self.assertEqual(fit_gguf(fixture(self.path,architecture="unknown"),32,8,1,self.profile)["status"],"UNCERTAIN")

    def test_split(self):
        self.assertEqual(fit_gguf(fixture(self.path,split=2),32,8,1,self.profile)["status"],"UNSUPPORTED")

    def test_tampered_plan(self):
        plan = fit_gguf(fixture(self.path),32,8,1,self.profile)
        plan["request"]["prompt_tokens"]=8
        with self.assertRaises(BudgetError):
            probe_gguf(plan,sys.executable)

    def test_runtime_parse(self):
        data = [{"n_prompt":32,"n_gen":8,"n_gpu_layers":0,"avg_ts":42.5,"type_k":"f16","type_v":"f16","build_commit":"abc"}]
        self.assertEqual(_parse_result(json.dumps(data),32,8)["combined_tokens_per_second"],42.5)

    def test_separate_measurements_not_combined(self):
        data = [{"n_prompt":32,"n_gen":0,"n_gpu_layers":0,"avg_ts":42.5},{"n_prompt":0,"n_gen":8,"n_gpu_layers":0,"avg_ts":10.0}]
        with self.assertRaises(BudgetError):
            _parse_result(json.dumps(data),32,8)

    def test_unexpected_kv_precision(self):
        data = [{"n_prompt":32,"n_gen":8,"n_gpu_layers":0,"avg_ts":42.5,"type_k":"q8_0","type_v":"f16"}]
        with self.assertRaises(BudgetError):
            _parse_result(json.dumps(data),32,8)

    def test_gpu_measurement_rejected(self):
        with self.assertRaises(BudgetError):
            _parse_result(json.dumps([{"n_prompt":32,"n_gen":8,"n_gpu_layers":1,"avg_ts":1}]),32,8)

    def test_memory_observation(self):
        evidence,raw = _execute([sys.executable,"-c","import time; time.sleep(.08); print('ok')"],5,GIB)
        self.assertIsNone(evidence["status"])
        self.assertEqual(raw.strip(),b"ok")
        if sys.platform in ("linux","darwin"):
            self.assertEqual(evidence["memory_measurement"],"child_peak_rss")
            self.assertGreater(evidence["peak_rss_bytes"],0)

    def test_timeout(self):
        evidence,_ = _execute([sys.executable,"-c","import time; time.sleep(2)"],0.1,GIB)
        self.assertEqual(evidence["status"],"TIMEOUT")

    def test_memory_budget(self):
        if sys.platform not in ("linux","darwin"):
            self.skipTest("exact child peak measurement requires Unix")
        evidence,_ = _execute([sys.executable,"-c","print(1)"],5,MIB)
        self.assertEqual(evidence["status"],"BUDGET_EXCEEDED")
