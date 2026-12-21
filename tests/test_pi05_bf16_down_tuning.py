"""CPU-only static contracts for the Pi05 M=650 BF16 down sweep."""

from __future__ import annotations

import ast
from pathlib import Path
import unittest

from enginetailor.backends.pi05_bf16_down_tuning import (
    DOWN_CONFIG_ENV,
    K16384,
    L_DOWN_SITES,
    M650,
    M650_ACTION_WIN_MS,
    M650_DOWN_ATTRIBUTION_MS,
    M650_SWEEP_CONFIGS,
    N2048,
    SM87_SHARED_MEMORY_PER_BLOCK_BYTES,
    SM87_SWEEP_SMEM_BUDGET_BYTES,
    DownConfig,
    down_config_from_env,
    down_config_signature,
    estimated_smem_bytes,
    parse_down_config,
    required_kernel_speedup,
    validate_down_config,
)


class TestPi05Bf16DownTuning(unittest.TestCase):
    def test_default_is_unchanged_without_explicit_env(self):
        self.assertIsNone(down_config_from_env({}))
        self.assertIsNone(down_config_from_env({DOWN_CONFIG_ENV: "  "}))
        self.assertEqual(
            down_config_signature({}),
            ("down_config", "default"),
        )

        # Pin the merged M=968 launch default without importing torch/Triton.
        ops_path = (
            Path(__file__).resolve().parents[1]
            / "enginetailor"
            / "backends"
            / "pi05_bf16_ops.py"
        )
        tree = ast.parse(ops_path.read_text())
        primary = None
        for node in tree.body:
            if (
                isinstance(node, ast.Assign)
                and any(
                    isinstance(target, ast.Name) and target.id == "_PRIMARY"
                    for target in node.targets
                )
            ):
                self.assertIsInstance(node.value, ast.Call)
                primary = {
                    keyword.arg: ast.literal_eval(keyword.value)
                    for keyword in node.value.keywords
                }
                break
        self.assertEqual(
            primary,
            {
                "BM": 128,
                "BN": 256,
                "BK": 64,
                "GM": 8,
                "num_warps": 8,
                "num_stages": 4,
            },
        )

    def test_cli_and_env_forms_parse_to_same_candidate(self):
        expected = DownConfig(64, 256, 64, 8, 8, 3)
        self.assertEqual(parse_down_config("64,256,64,8,8,3"), expected)
        self.assertEqual(
            parse_down_config("BM64_BN256_BK64_GM8_W8_S3"), expected
        )
        self.assertEqual(
            down_config_from_env(
                {DOWN_CONFIG_ENV: "BM64_BN256_BK64_GM8_W8_S3"}
            ),
            expected,
        )
        self.assertEqual(
            down_config_signature(
                {DOWN_CONFIG_ENV: "64,256,64,8,8,3"}
            ),
            ("down_config", expected.label()),
        )

    def test_fixed_shape_and_three_ms_target(self):
        self.assertEqual((M650, K16384, N2048), (650, 16_384, 2_048))
        self.assertEqual(L_DOWN_SITES, 18)
        self.assertEqual(M650_DOWN_ATTRIBUTION_MS, 33.804)
        self.assertEqual(M650_ACTION_WIN_MS, 3.0)
        expected = 1 / (1 - 3.0 / 33.804)
        self.assertAlmostEqual(required_kernel_speedup(), expected)
        with self.assertRaisesRegex(ValueError, "below attributed"):
            required_kernel_speedup(attributed_ms=3.0, saving_ms=3.0)

    def test_matrix_is_bounded_unique_and_smem_filtered(self):
        self.assertGreater(len(M650_SWEEP_CONFIGS), 1)
        self.assertLessEqual(len(M650_SWEEP_CONFIGS), 16)
        self.assertEqual(len(M650_SWEEP_CONFIGS), len(set(M650_SWEEP_CONFIGS)))
        self.assertEqual(
            M650_SWEEP_CONFIGS[0], DownConfig(64, 256, 64, 8, 8, 3)
        )
        self.assertLess(
            SM87_SWEEP_SMEM_BUDGET_BYTES,
            SM87_SHARED_MEMORY_PER_BLOCK_BYTES,
        )
        for config in M650_SWEEP_CONFIGS:
            with self.subTest(config=config.label()):
                self.assertIs(validate_down_config(config), config)
                self.assertLessEqual(
                    estimated_smem_bytes(config),
                    SM87_SWEEP_SMEM_BUDGET_BYTES,
                )

    def test_oversized_or_unbounded_candidates_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "shared-memory"):
            parse_down_config("BM128_BN256_BK128_GM8_W8_S4")
        with self.assertRaisesRegex(ValueError, "bounded sweep domain"):
            parse_down_config("BM256_BN64_BK64_GM8_W8_S2")
        with self.assertRaisesRegex(ValueError, "must be"):
            parse_down_config("BM64_BN256_missing")

    def test_compile_signature_and_runtime_are_keyed_on_config(self):
        root = Path(__file__).resolve().parents[1]
        runtime_source = (
            root / "enginetailor" / "models" / "pi05" / "runtime.py"
        ).read_text()
        runtime_tree = ast.parse(runtime_source)
        functions = {
            node.name: node
            for node in ast.walk(runtime_tree)
            if isinstance(node, ast.FunctionDef)
        }
        compile_forward = functions["_denoise_compile_forward"]
        calls = [
            node
            for node in ast.walk(compile_forward)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "compile_cache_signature"
        ]
        self.assertEqual(len(calls), 1)
        positional_names = {
            node.func.id
            for node in calls[0].args
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
        }
        self.assertIn("down_config_signature", positional_names)
        compile_source = (
            root / "enginetailor" / "models" / "pi05" / "compile.py"
        ).read_text()
        self.assertIn(
            "self.down_config_signature = down_config_signature()",
            compile_source,
        )


if __name__ == "__main__":
    unittest.main()
