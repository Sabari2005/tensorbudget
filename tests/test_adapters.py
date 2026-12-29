import copy
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tensorbudget.adapters import adapter_plan, adapter_probe, adapter_run
from tensorbudget.common import BudgetError
from tensorbudget.planner import seal

REFERENCE = "adapter_fixture:factory"


class AdapterTests(unittest.TestCase):
    def setUp(self):
        path = str(Path(__file__).resolve().parent)
        self.env = patch.dict(os.environ, {"PYTHONPATH": os.pathsep.join([path, os.environ.get("PYTHONPATH", "")])})
        self.env.start()
        self.addCleanup(self.env.stop)

    def spec(self):
        return {"config": {"updates": 20}, "candidates": [{"bytes": 2**30}, {"bytes": 2**20, "mode": "fail"},
                 {"bytes": 2**20, "value": 7}], "budget": {"host_gib": .25, "headroom_gib": .01}}

    def test_ordered_fallback_and_full_execution(self):
        plan = adapter_plan(REFERENCE, self.spec())
        self.assertEqual([c["status"] for c in plan["candidates"]], ["INFEASIBLE", "ESTIMATED", "ESTIMATED"])
        verified = adapter_probe(REFERENCE, plan)
        self.assertEqual(verified["status"], "PROBE_PASSED")
        self.assertEqual([o["status"] for o in verified["observations"]], ["OOM", "PASSED"])
        self.assertEqual(verified["observations"][-1]["metrics"]["updates"], 2)
        report = adapter_run(REFERENCE, verified)
        self.assertEqual(report["status"], "RUN_COMPLETED")
        self.assertEqual(report["result"]["metrics"], {"updates": 20, "value": 7})
        self.assertGreater(report["result"]["peak_rss_bytes"], 0)

    def test_invalid_integrity_unprobed_and_adapter_mismatch(self):
        plan = adapter_plan(REFERENCE, self.spec())
        with self.assertRaisesRegex(BudgetError, "passing probe"):
            adapter_run(REFERENCE, plan)
        with self.assertRaisesRegex(BudgetError, "does not match"):
            adapter_probe("adapter_fixture:other", plan)
        plan["workload"]["config"]["updates"] = 50
        with self.assertRaisesRegex(BudgetError, "integrity"):
            adapter_probe(REFERENCE, plan)

    def test_input_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)/"data"
            source.write_text("original")
            spec = self.spec()
            spec["input_files"] = [str(source)]
            plan = adapter_probe(REFERENCE, adapter_plan(REFERENCE, spec))
            source.write_text("changed")
            with self.assertRaisesRegex(BudgetError, "inputs changed"):
                adapter_run(REFERENCE, plan)

    def test_source_digest_change(self):
        plan = adapter_plan(REFERENCE, self.spec())
        plan["adapter_identity"]["source_sha256"] = "0"*64
        with self.assertRaisesRegex(BudgetError, "identity changed"):
            adapter_probe(REFERENCE, seal(plan))

    def test_timeout_and_budget(self):
        spec = self.spec()
        spec["candidates"] = [{"bytes": 2**20, "mode": "sleep"}]
        spec["budget"]["probe_seconds"] = .2
        result = adapter_probe(REFERENCE, adapter_plan(REFERENCE, spec))
        self.assertEqual(result["observations"][0]["status"], "TIMEOUT")
        spec["candidates"] = [{"bytes": 2**20, "mode": "allocate"}]
        spec["budget"].update(host_gib=.075, probe_seconds=5)
        result = adapter_probe(REFERENCE, adapter_plan(REFERENCE, spec))
        self.assertEqual(result["observations"][0]["status"], "BUDGET_EXCEEDED")

    def test_malformed_result_and_reference(self):
        spec = self.spec()
        spec["candidates"] = [{"bytes": 2**20, "mode": "invalid"}]
        result = adapter_probe(REFERENCE, adapter_plan(REFERENCE, spec))
        self.assertEqual(result["observations"][0]["status"], "ERROR")
        with self.assertRaises(BudgetError):
            adapter_plan("adapter_fixture:factory()", spec)
