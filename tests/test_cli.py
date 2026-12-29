import json
import tempfile
import unittest
from contextlib import redirect_stdout,redirect_stderr
from io import StringIO
from pathlib import Path

from tensorbudget.cli import main
from tensorbudget.common import BudgetError
from tensorbudget.inspect import inspect_model
from tensorbudget.planner import Planner
from tensorbudget.hardware import DeviceProfile
from tensorbudget.schema import Workload


class CliTests(unittest.TestCase):
    def test_doctor(self):
        with redirect_stdout(StringIO()) as stream:
            code=main(["doctor"])
        self.assertEqual(code,0)
        self.assertIn("effective_cores",json.loads(stream.getvalue()))

    def test_reject_malformed(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"bad.json"
            p.write_text('{"schema_version": 1}')
            with redirect_stderr(StringIO()):
                self.assertEqual(main(["plan","--workload",str(p)]),2)

    def test_dense_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"config.json"
            p.write_text(json.dumps({"model_type":"llama","num_hidden_layers":4,"hidden_size":128,"intermediate_size":256,"num_attention_heads":8,"num_key_value_heads":2,"vocab_size":1000}))
            self.assertEqual(inspect_model(p)["model"]["kv_heads"],2)

    def test_unsupported_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"config.json"
            p.write_text(json.dumps({"model_type":"mamba"}))
            self.assertEqual(inspect_model(p)["status"],"UNSUPPORTED")

    def test_invalid_model_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"config.json"
            p.write_text(json.dumps({"model_type":"llama","num_hidden_layers":4,"hidden_size":128,"intermediate_size":256,"num_attention_heads":0,"vocab_size":1000}))
            with self.assertRaises(BudgetError):
                inspect_model(p)

    def test_decoder_estimate_only(self):
        w=Workload.from_file(Path(__file__).parents[1]/"examples"/"decoder-estimate.json")
        plan=Planner(DeviceProfile.detect()).plan(w).data
        self.assertNotEqual(plan["status"],"ESTIMATED")
        self.assertTrue(all(c["estimate"]["executability"]=="estimate_only" for c in plan["candidates"]))


if __name__=="__main__":
    unittest.main()
