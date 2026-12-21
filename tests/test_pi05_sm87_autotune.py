import ast
import os
from pathlib import Path
import types
import unittest
from unittest import mock

from enginetailor.backends import pi05_sm87_autotune as autotune


class _Device:
    def __init__(self, device_type="cuda", index=0):
        self.type = device_type
        self.index = index


class _Cuda:
    def __init__(self, capabilities):
        self.capabilities = capabilities
        self.calls = []

    def get_device_capability(self, device=None):
        self.calls.append(device)
        index = getattr(device, "index", device)
        if index is None:
            index = 0
        return self.capabilities[index]


def _modules(capabilities=None, *, attached=True):
    calls = []

    def original(*args, **kwargs):
        calls.append((args, kwargs))
        return "original"

    config = types.SimpleNamespace(
        max_autotune_gemm=False,
        max_autotune_gemm_backends="ATEN",
    )
    utils = types.SimpleNamespace(is_big_gpu=original)
    torch_module = types.SimpleNamespace(cuda=_Cuda(capabilities or {0: (8, 7)}))
    if attached:
        torch_module._inductor = types.SimpleNamespace(config=config, utils=utils)
    return torch_module, config, utils, calls


class Sm87AutotuneTests(unittest.TestCase):
    def setUp(self):
        autotune._reset_for_tests()
        self.env = mock.patch.dict(os.environ, {}, clear=False)
        self.env.start()
        os.environ.pop("ENGINETAILOR_PI05_SM87_AUTOTUNE", None)

    def tearDown(self):
        autotune._reset_for_tests()
        self.env.stop()

    def test_default_off_does_not_query_cuda_import_or_mutate(self):
        torch_module, config, utils, _ = _modules()
        original = utils.is_big_gpu
        importer = mock.Mock(side_effect=AssertionError("must stay lazy"))

        mode = autotune.prepare_sm87_autotune(
            _Device(), torch_module=torch_module, import_module=importer
        )

        self.assertEqual(mode, "off")
        self.assertEqual(torch_module.cuda.calls, [])
        self.assertFalse(config.max_autotune_gemm)
        self.assertEqual(config.max_autotune_gemm_backends, "ATEN")
        self.assertIs(utils.is_big_gpu, original)
        importer.assert_not_called()

    def test_sm87_selects_explicit_config_with_already_imported_modules(self):
        torch_module, config, utils, _ = _modules()
        original = utils.is_big_gpu
        importer = mock.Mock(side_effect=AssertionError("already imported"))

        with mock.patch.dict(os.environ, {"ENGINETAILOR_PI05_SM87_AUTOTUNE": "1"}):
            mode = autotune.prepare_sm87_autotune(
                _Device(), torch_module=torch_module, import_module=importer
            )

        self.assertEqual(mode, "sm87-max-autotune-gemm-aten-triton-v1")
        self.assertTrue(config.max_autotune_gemm)
        self.assertEqual(config.max_autotune_gemm_backends, "ATEN,TRITON")
        self.assertIsNot(utils.is_big_gpu, original)
        importer.assert_not_called()

    def test_unimported_config_and_utils_are_loaded_then_configured(self):
        torch_module, config, utils, _ = _modules(attached=False)
        modules = {
            "torch._inductor.config": config,
            "torch._inductor.utils": utils,
        }
        importer = mock.Mock(side_effect=modules.__getitem__)

        with mock.patch.dict(os.environ, {"ENGINETAILOR_PI05_SM87_AUTOTUNE": "1"}):
            mode = autotune.prepare_sm87_autotune(
                _Device(), torch_module=torch_module, import_module=importer
            )

        self.assertEqual(mode, "sm87-max-autotune-gemm-aten-triton-v1")
        self.assertEqual(
            [call.args[0] for call in importer.call_args_list],
            ["torch._inductor.config", "torch._inductor.utils"],
        )
        self.assertTrue(config.max_autotune_gemm)
        self.assertEqual(config.max_autotune_gemm_backends, "ATEN,TRITON")

    def test_wrapper_allows_sm87_and_passes_other_gpu_to_original(self):
        torch_module, _, utils, calls = _modules({0: (8, 7), 1: (9, 0)})

        with mock.patch.dict(os.environ, {"ENGINETAILOR_PI05_SM87_AUTOTUNE": "1"}):
            autotune.prepare_sm87_autotune(
                _Device(index=0), torch_module=torch_module
            )
            self.assertIs(utils.is_big_gpu(), True)
            self.assertIs(utils.is_big_gpu(0), True)
            self.assertEqual(utils.is_big_gpu(index=1), "original")

        self.assertEqual(calls, [((), {"index": 1})])

    def test_non_sm87_never_imports_or_mutates(self):
        torch_module, config, utils, _ = _modules({0: (8, 6)})
        original = utils.is_big_gpu
        importer = mock.Mock(side_effect=AssertionError("must not import"))

        with mock.patch.dict(os.environ, {"ENGINETAILOR_PI05_SM87_AUTOTUNE": "1"}):
            mode = autotune.prepare_sm87_autotune(
                _Device(), torch_module=torch_module, import_module=importer
            )

        self.assertEqual(mode, "off")
        self.assertFalse(config.max_autotune_gemm)
        self.assertEqual(config.max_autotune_gemm_backends, "ATEN")
        self.assertIs(utils.is_big_gpu, original)
        importer.assert_not_called()

    def test_repeated_prepare_is_idempotent_and_disable_restores(self):
        torch_module, config, utils, _ = _modules()
        original = utils.is_big_gpu

        with mock.patch.dict(os.environ, {"ENGINETAILOR_PI05_SM87_AUTOTUNE": "1"}):
            first_mode = autotune.prepare_sm87_autotune(
                _Device(), torch_module=torch_module
            )
            first_wrapper = utils.is_big_gpu
            second_mode = autotune.prepare_sm87_autotune(
                _Device(), torch_module=torch_module
            )

        self.assertEqual(first_mode, second_mode)
        self.assertIs(utils.is_big_gpu, first_wrapper)
        self.assertIs(
            getattr(first_wrapper, "_ane_pi05_original_is_big_gpu"), original
        )

        off_mode = autotune.prepare_sm87_autotune(
            _Device(), torch_module=torch_module
        )
        self.assertEqual(off_mode, "off")
        self.assertFalse(config.max_autotune_gemm)
        self.assertEqual(config.max_autotune_gemm_backends, "ATEN")
        self.assertIs(utils.is_big_gpu, original)

    def test_compile_signature_changes_with_autotune_mode(self):
        base = ("default", ("cuda", 0))
        off = autotune.compile_cache_signature(
            *base, sm87_autotune="off"
        )
        on = autotune.compile_cache_signature(
            *base, sm87_autotune="sm87-max-autotune-gemm-aten-triton-v1"
        )

        self.assertNotEqual(off, on)
        self.assertEqual(off[-1], ("sm87_autotune", "off"))
        self.assertEqual(
            on[-1],
            ("sm87_autotune", "sm87-max-autotune-gemm-aten-triton-v1"),
        )

    def test_v_and_l_cache_signatures_are_both_keyed_on_autotune(self):
        source = (
            Path(__file__).resolve().parents[1]
            / "enginetailor"
            / "models"
            / "pi05"
            / "runtime.py"
        ).read_text()
        tree = ast.parse(source)
        functions = {
            node.name: node
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }

        for name in ("_embed_prefix_compiled", "_denoise_compile_forward"):
            with self.subTest(name=name):
                calls = [
                    node
                    for node in ast.walk(functions[name])
                    if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "compile_cache_signature"
                ]
                self.assertEqual(len(calls), 1)
                self.assertIn(
                    "sm87_autotune",
                    {keyword.arg for keyword in calls[0].keywords},
                )


if __name__ == "__main__":
    unittest.main()
