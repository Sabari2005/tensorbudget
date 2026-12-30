import unittest
from unittest.mock import patch

from tensorbudget.backends import describe_backends, get_backend, dispatch
from tensorbudget.common import BudgetError


class BackendTests(unittest.TestCase):
    def test_registered_capabilities(self):
        specs={b["name"]:b for b in describe_backends()["backends"]}
        self.assertEqual(set(specs),{"numpy_cpu","torch_cpu","mlx_native","llama_bench_cpu","decoder_estimator"})
        self.assertTrue(specs["torch_cpu"]["checkpoint"])
        self.assertEqual(specs["decoder_estimator"]["execution"],"estimate_only")
        self.assertIn("cuda",describe_backends()["experimental_devices"])

    def test_unknown_backend(self):
        with self.assertRaises(BudgetError):
            get_backend("unknown")

    def test_optional_dependency_discovery(self):
        with patch("tensorbudget.backends._version",return_value=None):
            specs={b["name"]:b for b in describe_backends()["backends"]}
            self.assertFalse(specs["numpy_cpu"]["available"])
            self.assertFalse(specs["torch_cpu"]["available"])

    def test_dispatch_rejects_estimator(self):
        with self.assertRaises(BudgetError):
            dispatch({"workload":{"model":{"kind":"dense_decoder"}}},None,lambda *a:None)
