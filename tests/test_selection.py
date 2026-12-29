import importlib.util
import unittest
from unittest.mock import patch

from tensorbudget.common import BudgetError
from tensorbudget.execution import probe, run
from tensorbudget.hardware import DeviceProfile
from tensorbudget.planner import Planner
from tensorbudget.schema import Workload
from test_checkpoint import work


@unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy required")
class SelectionTests(unittest.TestCase):
    def plan(self, dtypes=("fp64",)):
        w = work()
        w["permitted"] = {"dtypes": list(dtypes), "micro_batches": [1,2,4,8]}
        return Planner(DeviceProfile.detect()).plan(Workload.parse(w)).data

    def metrics(self, work, candidate, *args, **kwargs):
        micro = candidate["micro_batch"]
        elapsed = {8: .5, 4: .1, 2: .2, 1: .3}[micro]
        return {"status": "PASSED", "peak_rss_bytes": 40*1024**2+micro*1024, "elapsed_seconds": elapsed}

    def test_default_stops_at_first_pass(self):
        with patch("tensorbudget.execution._run_worker",side_effect=self.metrics) as mocked:
            result = probe(self.plan())
        self.assertEqual(mocked.call_count,1)
        self.assertEqual(result["selected"],"fp64-mb8")
        self.assertEqual(result["selection_policy"],"first-fit")

    def test_lowest_rss_selection(self):
        with patch("tensorbudget.execution._run_worker",side_effect=self.metrics):
            result = probe(self.plan(),max_candidates=4,selection="lowest-rss")
        self.assertEqual(result["selected"],"fp64-mb1")
        self.assertEqual(len(result["observations"]),4)

    def test_fastest_selection(self):
        with patch("tensorbudget.execution._run_worker",side_effect=self.metrics):
            result = probe(self.plan(),max_candidates=4,selection="fastest")
        self.assertEqual(result["selected"],"fp64-mb4")

    def test_no_precision_downgrade_after_success(self):
        with patch("tensorbudget.execution._run_worker",side_effect=self.metrics) as mocked:
            result = probe(self.plan(("fp64","fp32")),max_candidates=8,selection="lowest-rss")
        self.assertEqual(mocked.call_count,4)
        self.assertEqual(result["selected"],"fp64-mb1")

    def test_fallback_to_next_allowed_precision_only_if_no_pass(self):
        def metrics(work,candidate,*args,**kwargs):
            if candidate["dtype"]=="fp64":
                return {"status":"OOM"}
            return self.metrics(work,candidate)
        with patch("tensorbudget.execution._run_worker",side_effect=metrics):
            result = probe(self.plan(("fp64","fp32")),max_candidates=8,selection="fastest")
        self.assertEqual(result["selected"],"fp32-mb4")
        self.assertEqual(len(result["observations"]),8)

    def test_real_probes_then_run_selected_candidate(self):
        result = probe(self.plan(),max_candidates=4,selection="lowest-rss")
        self.assertEqual(result["status"],"PROBE_PASSED")
        passed = [o for o in result["observations"] if o["status"]=="PASSED"]
        self.assertEqual(len(passed),4)
        winner = next(o for o in passed if o["candidate_id"]==result["selected"])
        self.assertEqual(winner["peak_rss_bytes"],min(o["peak_rss_bytes"] for o in passed))
        self.assertEqual(run(result)["status"],"RUN_COMPLETED")

    def test_invalid_selection(self):
        with self.assertRaises(BudgetError):
            probe(self.plan(),selection="invalid")
