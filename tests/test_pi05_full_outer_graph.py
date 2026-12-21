from contextlib import contextmanager, nullcontext
import inspect
import os
import types
import unittest
from unittest import mock

import pytest

pytest.importorskip("transformers")

import torch

from enginetailor.models.pi05 import runtime as runtime_pi05
from enginetailor.models.pi05.compile import Pi05Compiled
from enginetailor.models.pi05.graph_full import (
    FULL_OUTER_FLOW_STEPS,
    Pi05FullOuterGraph,
    full_outer_graph_enabled,
)


class _FakeStream:
    def wait_stream(self, other):
        del other


class _FakeCUDAGraph:
    def __init__(self):
        self.body = None
        self.replays = 0

    def replay(self):
        self.replays += 1
        # CPU ops execute eagerly inside the fake capture context, so the
        # production path's mandatory first replay has no additional fake body
        # until the test installs one below.
        if self.body is None:
            return
        self.body()


class _FakeCudaRuntime:
    def __init__(self):
        self.graphs = []
        self.syncs = 0
        self.current = _FakeStream()

    def Stream(self):
        return _FakeStream()

    def current_stream(self):
        return self.current

    def stream(self, stream):
        del stream
        return nullcontext()

    def synchronize(self):
        self.syncs += 1

    def CUDAGraph(self):
        graph = _FakeCUDAGraph()
        self.graphs.append(graph)
        return graph

    @contextmanager
    def graph(self, graph):
        del graph
        yield

    def patches(self):
        return (
            mock.patch.object(torch.cuda, "Stream", self.Stream),
            mock.patch.object(torch.cuda, "current_stream", self.current_stream),
            mock.patch.object(torch.cuda, "stream", self.stream),
            mock.patch.object(torch.cuda, "synchronize", self.synchronize),
            mock.patch.object(torch.cuda, "CUDAGraph", self.CUDAGraph),
            mock.patch.object(torch.cuda, "graph", self.graph),
        )


class _FakeNet:
    def __init__(self):
        self.step_calls = 0

    def denoise_step(self, kv, x, denoise_cache, cond):
        del denoise_cache
        self.step_calls += 1
        velocity = kv.key_cache[0].reshape(1, 1).expand_as(x)
        return velocity + cond.reshape(1, 1).expand_as(x)


class _FakeAState:
    def __init__(self):
        self.net = _FakeNet()
        self.prefix_len = 4
        self.graph = None
        self.kv = types.SimpleNamespace(
            key_cache=[torch.zeros(1, 1)],
            value_cache=[torch.zeros(1, 1)],
            _actual_seq_len=0,
        )
        self.denoise_cache = None
        self.x_static = None
        self.cond_static = None
        self.step_idx = None
        self._adarms_built = None
        self._adarms_steps = 0
        self._kvcat_fuser = None
        self._quant_wraps = []
        self._a_megakernel_wraps = []
        self._a_seam_wraps = []
        self._flashinfer_a = None

    def refresh_denoise_cache(self, cache):
        if self.denoise_cache is None:
            self.denoise_cache = (
                cache[0].clone(),
                cache[1].clone(),
                (cache[2][0].clone(), cache[2][1].clone()),
            )
        else:
            for target, source in zip(
                (
                    self.denoise_cache[0],
                    self.denoise_cache[1],
                    self.denoise_cache[2][0],
                    self.denoise_cache[2][1],
                ),
                (cache[0], cache[1], cache[2][0], cache[2][1]),
            ):
                target.copy_(source)

    def prepare_capture(self, x0, cond0, all_conds):
        del all_conds
        self.x_static = x0.clone()
        self.cond_static = cond0.clone()

    def capture_scope(self):
        return nullcontext()


class _FakeCompiledL:
    def __init__(self, kv):
        self.kv = kv
        self.calls = 0

    def __call__(self, embs, mask, position_ids):
        self.calls += 1
        value = (
            embs.float().mean()
            + mask.float().mean()
            + position_ids.float().mean()
        )
        self.kv.key_cache[0].fill_(value)
        self.kv.value_cache[0].fill_(value)
        return embs * 2


def _denoise_cache():
    return (
        torch.zeros(1, 1, 2, 6),
        torch.arange(2).reshape(1, 2),
        (torch.ones(1, 2, 2), torch.zeros(1, 2, 2)),
    )


class FullOuterGraphTests(unittest.TestCase):
    def setUp(self):
        self.env = mock.patch.dict(os.environ, {}, clear=False)
        self.env.start()
        os.environ.pop("ENGINETAILOR_PI05_FULL_OUTER_GRAPH", None)
        os.environ.pop("ENGINETAILOR_PI05_FULL_OUTER_GRAPH_STRICT", None)

    def tearDown(self):
        self.env.stop()

    def _with_fake_cuda(self, fn):
        runtime = _FakeCudaRuntime()
        patchers = runtime.patches()
        for patcher in patchers:
            patcher.start()
        try:
            return runtime, fn(runtime)
        finally:
            for patcher in reversed(patchers):
                patcher.stop()

    def test_env_is_default_off(self):
        self.assertFalse(full_outer_graph_enabled())
        for value in ("1", "true", "on", "yes"):
            with self.subTest(value=value), mock.patch.dict(
                os.environ, {"ENGINETAILOR_PI05_FULL_OUTER_GRAPH": value}
            ):
                self.assertTrue(full_outer_graph_enabled())

    def test_flat_capture_has_no_child_replay_and_refreshes_v_and_noise(self):
        def exercise(runtime):
            a_state = _FakeAState()
            compiled_l = _FakeCompiledL(a_state.kv)
            outer = Pi05FullOuterGraph(
                compiled_l,
                a_state,
                "cpu",
                execution_signature=("test", "flat"),
            )
            mask = torch.ones(1, 4)
            positions = torch.arange(4).reshape(1, 4)
            conds = torch.arange(
                FULL_OUTER_FLOW_STEPS, dtype=torch.float32
            ).reshape(FULL_OUTER_FLOW_STEPS, 1)
            cache = _denoise_cache()
            prefix1 = torch.arange(4, dtype=torch.float32).reshape(1, 4)
            noise1 = torch.tensor([[20.0, 21.0]])

            first = outer.run(
                prefix1, mask, positions, noise1, cache, conds
            )
            first_snapshot = first.clone()
            self.assertIsNone(a_state.graph)
            self.assertEqual(len(runtime.graphs), 1)
            self.assertEqual(compiled_l.calls, 1 + outer.warmup_iters + 1)
            self.assertEqual(
                a_state.net.step_calls,
                outer.warmup_iters + FULL_OUTER_FLOW_STEPS,
            )

            # The fake CUDA runtime cannot record CPU tensor ops. The mandatory
            # post-capture replay above is therefore a no-op; install the exact
            # flat replay body after proving capture issued L + 10 raw A calls
            # (and never a child graph launch).
            def replay_body():
                outer.l_output_static = compiled_l(
                    outer.prefix_embs_static,
                    outer.mask_static,
                    outer.position_ids_static,
                )
                x = outer.x_static
                for step in range(FULL_OUTER_FLOW_STEPS):
                    v = a_state.net.denoise_step(
                        a_state.kv,
                        x,
                        a_state.denoise_cache,
                        conds[step : step + 1],
                    )
                    x = x - v / FULL_OUTER_FLOW_STEPS
                outer.output_static.copy_(x)

            outer.graph.body = replay_body
            prefix2 = prefix1 + 7
            noise2 = noise1 + 13
            second = outer.run(
                prefix2, mask, positions, noise2, cache, conds
            )
            self.assertTrue(torch.equal(first, first_snapshot))
            self.assertFalse(torch.equal(first, second))
            self.assertEqual(outer.replay_count, 2)
            self.assertEqual(outer.prefix_copy_count, 1)
            self.assertEqual(outer.noise_copy_count, 1)
            self.assertEqual(outer.mask_copy_count, 0)
            self.assertEqual(outer.position_copy_count, 0)

            # Compute the same loop independently from the second request.
            value = (
                prefix2.float().mean()
                + mask.float().mean()
                + positions.float().mean()
            )
            expected = noise2.clone()
            for step in range(FULL_OUTER_FLOW_STEPS):
                expected = expected - (
                    value + conds[step : step + 1]
                ) / FULL_OUTER_FLOW_STEPS
            self.assertTrue(torch.allclose(second, expected))
            return outer

        runtime, outer = self._with_fake_cuda(exercise)
        self.assertEqual(runtime.graphs[0].replays, 2)
        self.assertEqual(outer.capture_count, 1)

    def test_changed_orchestration_source_fails_closed(self):
        def exercise(runtime):
            del runtime
            a_state = _FakeAState()
            outer = Pi05FullOuterGraph(
                _FakeCompiledL(a_state.kv), a_state, "cpu"
            )
            prefix = torch.ones(1, 4)
            mask = torch.ones(1, 4)
            positions = torch.arange(4).reshape(1, 4)
            noise = torch.ones(1, 2)
            conds = torch.arange(
                FULL_OUTER_FLOW_STEPS, dtype=torch.float32
            ).reshape(FULL_OUTER_FLOW_STEPS, 1)
            cache = _denoise_cache()
            outer.run(prefix, mask, positions, noise, cache, conds)
            outer.graph.body = lambda: None

            changed_cache = tuple(cache)
            changed_cache = (
                changed_cache[0].clone(),
                changed_cache[1],
                changed_cache[2],
            )
            with self.assertRaisesRegex(
                RuntimeError, "orchestration tensors changed"
            ):
                outer.run(
                    prefix, mask, positions, noise, changed_cache, conds
                )

        self._with_fake_cuda(exercise)

    def test_cpu_bypasses_full_graph_even_when_requested(self):
        owner = object.__new__(Pi05Compiled)
        owner.device = torch.device("cpu")
        with mock.patch.dict(
            os.environ, {"ENGINETAILOR_PI05_FULL_OUTER_GRAPH": "1"}
        ), mock.patch(
            "enginetailor.models.pi05.graph_full.Pi05FullOuterGraph"
        ) as graph_cls:
            result = owner._run_full_outer(
                *(torch.ones(1, 4),) * 4,
                FULL_OUTER_FLOW_STEPS,
                torch.ones(1, 2),
                1,
                2,
                1,
            )
        self.assertIsNone(result)
        graph_cls.assert_not_called()

    def test_strict_mode_rejects_non_ten_step_contract(self):
        owner = object.__new__(Pi05Compiled)
        owner.device = torch.device("cuda")
        owner.stages = {"L"}
        owner._full_outer_graph_warned = set()
        with mock.patch.dict(
            os.environ,
            {
                "ENGINETAILOR_PI05_FULL_OUTER_GRAPH": "1",
                "ENGINETAILOR_PI05_FULL_OUTER_GRAPH_STRICT": "1",
            },
        ):
            with self.assertRaisesRegex(RuntimeError, "exactly 10 flow steps"):
                owner._run_full_outer(
                    *(torch.ones(1, 4),) * 4,
                    9,
                    torch.ones(1, 2),
                    1,
                    2,
                    1,
                )

    def test_capture_failure_is_cached_by_execution_signature(self):
        class FailingOuter:
            instances = 0
            runs = 0

            def __init__(
                self,
                compiled_l,
                a_graph,
                device,
                *,
                flashinfer_l=None,
                execution_signature=None,
            ):
                del compiled_l, a_graph, device, flashinfer_l
                type(self).instances += 1
                self.execution_signature = execution_signature

            @staticmethod
            def signature_for(*args, kv=None, execution_signature=None):
                del args, kv
                return ("fixed-test-signature", execution_signature)

            def run(self, *args):
                del args
                type(self).runs += 1
                raise RuntimeError("mock flat capture rejected")

        owner = object.__new__(Pi05Compiled)
        owner.device = torch.device("cuda")
        owner.dtype = torch.float32
        owner.stages = {"L"}
        owner.l_mode = "default"
        owner.a_mode = "default"
        owner.fi_split_kv_modes = ("off", "off")
        owner.prefix_len = 4
        owner.net = types.SimpleNamespace(
            paligemma_with_expert=types.SimpleNamespace(
                paligemma=types.SimpleNamespace(
                    language_model=types.SimpleNamespace(
                        config=types.SimpleNamespace(
                            _attn_implementation="eager"
                        )
                    )
                )
            )
        )
        owner.kv = types.SimpleNamespace(
            key_cache=[torch.zeros(1, 1)],
            value_cache=[torch.zeros(1, 1)],
            _actual_seq_len=0,
        )
        owner.graph = types.SimpleNamespace(
            attention_backend="sdpa",
            a_megakernel_signature=("off", None),
            a_seam_fusion_signature=("off", None),
        )
        owner._full_outer_graph = None
        owner._full_outer_graph_failed_sig = None
        owner._full_outer_graph_warned = set()
        owner._prepare_flashinfer_l = mock.Mock(return_value=None)
        owner._lprefix = mock.Mock(return_value=mock.Mock())

        cache = _denoise_cache()
        conds = torch.arange(
            FULL_OUTER_FLOW_STEPS, dtype=torch.float32
        ).reshape(FULL_OUTER_FLOW_STEPS, 1)
        orch = mock.Mock()
        orch.denoise.return_value = (cache, conds)
        inputs = (torch.ones(1, 4),) * 4

        with mock.patch.dict(
            os.environ,
            {
                "ENGINETAILOR_PI05_FULL_OUTER_GRAPH": "1",
                "ENGINETAILOR_PI05_FULL_OUTER_GRAPH_STRICT": "0",
            },
        ), mock.patch(
            "enginetailor.models.pi05.graph_full.Pi05FullOuterGraph", FailingOuter
        ), mock.patch(
            "enginetailor.backends.pi05_orch_cache.orch_cache_enabled",
            return_value=True,
        ), mock.patch(
            "enginetailor.backends.pi05_orch_cache.get_orch_cache",
            return_value=orch,
        ), mock.patch("builtins.print") as print_mock:
            first = owner._run_full_outer(
                *inputs,
                FULL_OUTER_FLOW_STEPS,
                torch.ones(1, 2),
                1,
                2,
                1,
            )
            second = owner._run_full_outer(
                *inputs,
                FULL_OUTER_FLOW_STEPS,
                torch.ones(1, 2),
                1,
                2,
                1,
            )

        self.assertIsNone(first)
        self.assertIsNone(second)
        self.assertEqual(FailingOuter.instances, 1)
        self.assertEqual(FailingOuter.runs, 1)
        self.assertEqual(print_mock.call_count, 1)
        self.assertIsNone(owner._full_outer_graph)
        self.assertIsNotNone(owner._full_outer_graph_failed_sig)

    def test_candidate_gate_still_owns_compile_route(self):
        source = inspect.getsource(runtime_pi05.forward_candidate)
        self.assertIn("break_stage is None", source)
        self.assertIn('device.type == "cuda"', source)
        compiled_source = inspect.getsource(Pi05Compiled.run)
        self.assertIn("_run_full_outer", compiled_source)


if __name__ == "__main__":
    unittest.main()
