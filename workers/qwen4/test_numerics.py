"""Policy checks run without a checkpoint or GPU."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from numerics import configure_reductions, enabled


class Reductions(unittest.TestCase):
    def setUp(self):
        self.matmul = SimpleNamespace(allow_bf16_reduced_precision_reduction=True)
        self.cuda = SimpleNamespace(matmul=self.matmul, preferred_blas_library=Mock())

    def test_switches_require_explicit_one(self):
        flag = "OKTIN_Q4_FIXED_HC"
        with patch.dict("os.environ", {}, clear=True):
            self.assertFalse(enabled(flag))
        for mode, value in (("0", False), ("1", True)):
            with patch.dict("os.environ", {flag: mode}):
                self.assertIs(enabled(flag), value)
        for mode in ("", "off", "01", "yes", "2"):
            with patch.dict("os.environ", {flag: mode}), self.assertRaisesRegex(ValueError, flag):
                enabled(flag)

    def test_default_preserves_torch(self):
        configure_reductions(self.cuda, "0")
        self.cuda.preferred_blas_library.assert_not_called()
        self.assertIs(self.matmul.allow_bf16_reduced_precision_reduction, True)

    def test_strict_disables_bf16_partials_and_split_k(self):
        configure_reductions(self.cuda, "1")
        self.cuda.preferred_blas_library.assert_called_once_with("cublaslt")
        self.assertEqual(self.matmul.allow_bf16_reduced_precision_reduction, (False, False))

    def test_invalid_fails_before_backend_change(self):
        with self.assertRaisesRegex(ValueError, "OKTIN_Q4_STRICT_GEMM"):
            configure_reductions(self.cuda, "true")
        self.cuda.preferred_blas_library.assert_not_called()
        self.assertIs(self.matmul.allow_bf16_reduced_precision_reduction, True)
