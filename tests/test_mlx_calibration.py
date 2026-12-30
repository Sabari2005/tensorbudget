import copy
import importlib.util
import unittest
from unittest.mock import patch

from tensorbudget.calibration import _key, _shape, build_calibration, evidence_record, validate_calibration
from tensorbudget.common import BudgetError, digest
from tensorbudget.estimate import estimate
from tensorbudget.execution import probe, run
from tensorbudget.hardware import DeviceProfile
from tensorbudget.planner import Planner, seal
from tensorbudget.runtime_identity import mlx_runtime_identity
from tensorbudget.schema import Workload
from test_core import profile
from test_mlx import spec


def records(allocator_ratio):
    output=[]
    runtime=mlx_runtime_identity()
    runtime["mlx"]=runtime["mlx"] or "test"
    runtime["numpy"]=runtime["numpy"] or "test"
    for n in range(60,66):
        w=spec()
        w["dataset"]["samples"]=n
        w=Workload.parse(w)
        modeled=estimate(w,"fp32",4)
        output.append({"key":_key(w.data,"fp32",profile().fingerprint(),runtime),
                       "shape":_shape(w.data,4),"analytical_bytes":modeled["peak_bytes"],
                       "observed_bytes":modeled["peak_bytes"]//2,
                       "allocator_analytical_bytes":modeled["mlx_peak_bytes"],
                       "allocator_observed_bytes":max(1,int(modeled["mlx_peak_bytes"]*allocator_ratio)),
                       "report_digest":digest({"n":n,"allocator_ratio":allocator_ratio})})
    return output


class MlxCalibrationTests(unittest.TestCase):
    def test_independent_admission_guard(self):
        snapshot=build_calibration(records(1000))
        self.assertEqual(validate_calibration(snapshot),snapshot)
        group=snapshot["groups"][0]
        self.assertEqual(group["status"],"VALIDATED")
        self.assertEqual(group["allocator"]["status"],"VALIDATED")
        lo,hi=group["envelope"]["samples"]
        w=spec()
        w["dataset"]["samples"]=(lo+hi)//2
        w["budget"]["mlx_gib"]=.001
        with patch("tensorbudget.planner.mlx_runtime_identity",return_value=group["key"]["runtime"]):
            raw=Planner(profile()).plan(Workload.parse(w)).data
            calibrated=Planner(profile(),snapshot).plan(Workload.parse(w)).data
        self.assertEqual(raw["status"],"ESTIMATED")
        self.assertEqual(calibrated["status"],"INFEASIBLE")
        e=calibrated["candidates"][0]["estimate"]
        self.assertEqual(e["calibration"]["status"],"MATCHED")
        self.assertEqual(e["calibration"]["allocator"]["status"],"MATCHED")
        self.assertGreater(e["calibration"]["allocator"]["admission_peak_bytes"],e["mlx_peak_bytes"])
        self.assertEqual(e["calibration"]["admission_peak_bytes"],e["peak_bytes"])

    def test_duplicate_shape_allocator_holdout_failure(self):
        evidence=sorted(records(.5),key=lambda r:digest(r["shape"]))
        duplicate=copy.deepcopy(evidence[2])
        duplicate["report_digest"]=digest("duplicate allocator peak")
        duplicate["observed_bytes"]//=2
        duplicate["allocator_observed_bytes"]=duplicate["allocator_analytical_bytes"]*3
        group=build_calibration(evidence+[duplicate])["groups"][0]
        self.assertEqual(group["status"],"VALIDATED")
        self.assertEqual(group["allocator"]["status"],"HOLDOUT_MISS")
        self.assertEqual(group["allocator"]["distinct_shapes"],6)

    def test_invalid_allocator_evidence(self):
        evidence=records(.5)
        del evidence[0]["allocator_observed_bytes"]
        with self.assertRaises(BudgetError):
            build_calibration(evidence)
        evidence=records(.5)
        evidence[0]["key"]["runtime"]["backend"]="mlx_metal"
        with self.assertRaises(BudgetError):
            build_calibration(evidence)

    @unittest.skipUnless(importlib.util.find_spec("mlx") and importlib.util.find_spec("numpy"),"MLX runtime required")
    def test_actual_allocator_evidence(self):
        w=Workload.parse(spec(3))
        verified=probe(Planner(DeviceProfile.detect()).plan(w).data)
        self.assertEqual(verified["status"],"PROBE_PASSED",verified)
        report=run(verified)
        self.assertEqual(report["status"],"RUN_COMPLETED",report)
        record=evidence_record(verified,report)
        self.assertEqual(record["allocator_observed_bytes"],report["result"]["mlx_peak_memory_bytes"])
        invalid=copy.deepcopy(report)
        invalid["result"]["mlx_peak_memory_bytes"]=invalid["result"]["mlx_budget_bytes"]+1
        invalid=seal(invalid)
        with self.assertRaisesRegex(BudgetError,"allocator evidence"):
            evidence_record(verified,invalid)
