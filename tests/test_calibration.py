import copy
import importlib.util
import unittest

from tensorbudget.calibration import build_calibration, evidence_record, validate_calibration
from tensorbudget.common import BudgetError, digest
from tensorbudget.execution import probe, run
from tensorbudget.hardware import DeviceProfile
from tensorbudget.planner import Planner
from tensorbudget.runtime_identity import numpy_runtime_identity
from tensorbudget.schema import Workload
from test_core import fixture, profile


def record(n,ratio,hardware=None):
    w=fixture()
    w["dataset"]["samples"]=n
    key={"estimator":"mlp_peak_v1","hardware_fingerprint":hardware or profile().fingerprint(),"runtime":numpy_runtime_identity(),"kind":"numpy_mlp","mode":"train","dtype":"fp32","dataset_source":"synthetic","weights_source":"synthetic"}
    key["runtime"]["numpy"]=key["runtime"]["numpy"] or "test"
    shape={"input_dim":8,"hidden_dim":16,"classes":3,"samples":n,"validation_samples":32,"effective_batch":8,"micro_batch":8,"steps":10}
    return {"key":key,"shape":shape,"analytical_bytes":100000000,"observed_bytes":int(100000000*ratio),"report_digest":digest({"n":n,"ratio":ratio})}


class CalibrationTests(unittest.TestCase):
    def test_heldout_validation(self):
        snapshot=build_calibration([record(n,.8) for n in range(60,66)])
        group=snapshot["groups"][0]
        self.assertEqual(group["status"],"VALIDATED")
        self.assertEqual(group["train_shapes"],4)
        self.assertEqual(group["holdout_shapes"],2)
        self.assertEqual(group["holdout_covered"],2)
        self.assertEqual(group["calibrated_holdout_median_ape"],0)
        self.assertEqual(validate_calibration(snapshot),snapshot)

    def test_holdout_miss(self):
        records=sorted([record(n,.5) for n in range(60,66)],key=lambda r:digest(r["shape"]))
        records[2]["observed_bytes"]=100000000
        self.assertEqual(build_calibration(records)["groups"][0]["status"],"HOLDOUT_MISS")

    def test_minimum_distinct_shapes_and_duplicate_reports(self):
        records=[record(n,.8) for n in range(60,65)]
        self.assertEqual(build_calibration(records)["groups"][0]["status"],"INSUFFICIENT_DATA")
        with self.assertRaises(BudgetError):
            build_calibration(records+records[:1])

    def test_tampering(self):
        snapshot=build_calibration([record(n,.8) for n in range(60,66)])
        snapshot["groups"][0]["guarded_upper_ratio"]=0.1
        with self.assertRaises(BudgetError):
            validate_calibration(snapshot)

    @unittest.skipUnless(importlib.util.find_spec("numpy"),"numpy required")
    def test_admission_guard_and_out_of_range(self):
        records=[record(n,3.0) for n in range(60,66)]
        snapshot=build_calibration(records)
        lo,hi=snapshot["groups"][0]["envelope"]["samples"]
        w=fixture(budget=.15)
        w["dataset"]["samples"]=(lo+hi)//2
        w["permitted"]={"dtypes":["fp32"],"micro_batches":[8]}
        baseline=Planner(profile()).plan(Workload.parse(w)).data
        calibrated=Planner(profile(),snapshot).plan(Workload.parse(w)).data
        self.assertEqual(baseline["status"],"ESTIMATED")
        self.assertEqual(calibrated["status"],"INFEASIBLE")
        self.assertEqual(calibrated["candidates"][0]["estimate"]["calibration"]["status"],"MATCHED")
        w["dataset"]["samples"]=100
        other=Planner(profile(),snapshot).plan(Workload.parse(w)).data
        self.assertEqual(other["candidates"][0]["estimate"]["calibration"]["status"],"OUT_OF_RANGE")
        self.assertEqual(other["status"],"ESTIMATED")

    @unittest.skipUnless(importlib.util.find_spec("numpy"),"numpy required")
    def test_no_lowering_admission_peak(self):
        snapshot=build_calibration([record(n,.3) for n in range(60,66)])
        lo,hi=snapshot["groups"][0]["envelope"]["samples"]
        w=fixture()
        w["dataset"]["samples"]=(lo+hi)//2
        w["permitted"]={"dtypes":["fp32"],"micro_batches":[8]}
        plan=Planner(profile(),snapshot).plan(Workload.parse(w)).data
        e=plan["candidates"][0]["estimate"]
        self.assertEqual(e["calibration"]["admission_peak_bytes"],e["peak_bytes"])

    def test_profile_mismatch_falls_back(self):
        snapshot=build_calibration([record(n,.8,hardware="f"*64) for n in range(60,66)])
        w=fixture()
        w["permitted"]={"dtypes":["fp32"],"micro_batches":[8]}
        plan=Planner(profile(),snapshot).plan(Workload.parse(w)).data
        self.assertEqual(plan["candidates"][0]["estimate"]["calibration"]["status"],"NO_MATCH")

    @unittest.skipUnless(importlib.util.find_spec("numpy"),"numpy required")
    def test_real_evidence_and_digest_validation(self):
        w=fixture(budget=1)
        w["permitted"]={"dtypes":["fp32"],"micro_batches":[8]}
        plan=probe(Planner(DeviceProfile.detect()).plan(Workload.parse(w)).data)
        report=run(plan)
        r=evidence_record(plan,report)
        self.assertEqual(r["observed_bytes"],report["result"]["peak_rss_bytes"])
        self.assertEqual(build_calibration([r])["groups"][0]["status"],"INSUFFICIENT_DATA")
        tampered=copy.deepcopy(report)
        tampered["result"]["peak_rss_bytes"]=1
        with self.assertRaises(BudgetError):
            evidence_record(plan,tampered)


if __name__=="__main__":
    unittest.main()
