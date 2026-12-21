from contextlib import contextmanager, nullcontext
import inspect
import os
import types
import unittest
from unittest import mock

import pytest

pytest.importorskip("transformers")

import torch

from enginetailor.models.pi05 import runtime as candidate_runtime
from enginetailor.models.pi05.compile import Pi05Compiled
from enginetailor.models.pi05.graph_l import Pi05CompiledLGraph, l_outer_graph_enabled


class _FakeStream:
    def wait_stream(self, other):
        del other


class _FakeCUDAGraph:
    def __init__(self):
        self.body = None
        self.replays = 0

    def replay(self):
        self.replays += 1
        self.body()


class _FakeCudaRuntime:
    def __init__(self):
        self.active_graph = None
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
        self.active_graph = graph
        try:
            yield
        finally:
            self.active_graph = None

    def patches(self):
        return (
            mock.patch.object(torch.cuda, "Stream", self.Stream),
            mock.patch.object(torch.cuda, "current_stream", self.current_stream),
            mock.patch.object(torch.cuda, "stream", self.stream),
            mock.patch.object(torch.cuda, "synchronize", self.synchronize),
            mock.patch.object(torch.cuda, "CUDAGraph", self.CUDAGraph),
            mock.patch.object(torch.cuda, "graph", self.graph),
        )


class _FakeCompiledL:
    """CPU callable that mimics graph-written KV + 18 fixed FI outputs."""

    def __init__(self, runtime, width=4):
        self.runtime = runtime
        self.calls = 0
        self.kv = torch.zeros(1, width)
        self.outputs = tuple(torch.empty(1, width) for _ in range(18))

    def _execute(self, embs, mask, position_ids):
        self.calls += 1
        value = embs.reshape(1, -1) + mask.reshape(1, -1).to(embs.dtype)
        value = value + position_ids.reshape(1, -1).to(embs.dtype)
        if self.kv.shape != value.shape:
            self.kv = torch.empty_like(value)
            self.outputs = tuple(torch.empty_like(value) for _ in range(18))
        self.kv.copy_(value)
        for layer_idx, output in enumerate(self.outputs):
            output.copy_(value + layer_idx)
        return value * 2

    def __call__(self, embs, mask, position_ids):
        result = self._execute(embs, mask, position_ids)
        if self.runtime.active_graph is not None:
            self.runtime.active_graph.body = (
                lambda: self._execute(embs, mask, position_ids)
            )
        return result


class CompiledLOuterGraphTests(unittest.TestCase):
    def setUp(self):
        self.env = mock.patch.dict(os.environ, {}, clear=False)
        self.env.start()
        os.environ.pop("ENGINETAILOR_PI05_L_OUTER_GRAPH", None)
        os.environ.pop("ENGINETAILOR_PI05_L_OUTER_GRAPH_STRICT", None)

    def tearDown(self):
        self.env.stop()

    def _run_with_fake_cuda(self, fn):
        runtime = _FakeCudaRuntime()
        patches = runtime.patches()
        for patcher in patches:
            patcher.start()
        try:
            return runtime, fn(runtime)
        finally:
            for patcher in reversed(patches):
                patcher.stop()

    def test_env_is_default_off(self):
        self.assertFalse(l_outer_graph_enabled())
        for value in ("1", "true", "on", "yes"):
            with self.subTest(value=value), mock.patch.dict(
                os.environ, {"ENGINETAILOR_PI05_L_OUTER_GRAPH": value}
            ):
                self.assertTrue(l_outer_graph_enabled())

    def test_default_off_calls_compiled_l_without_constructing_graph(self):
        owner = object.__new__(Pi05Compiled)
        owner._compiled_L = mock.Mock()
        owner.device = torch.device("cuda")
        owner.prefix_len = 4
        owner.kv = types.SimpleNamespace(_actual_seq_len=0)
        owner._l_outer_graph = None
        owner._l_outer_graph_failed_sig = None
        owner._l_outer_graph_warned = set()
        args = (torch.ones(1, 4),) * 3

        with mock.patch("enginetailor.models.pi05.graph_l.Pi05CompiledLGraph") as graph_cls:
            owner._run_lprefix(*args)
        owner._compiled_L.assert_called_once_with(*args)
        graph_cls.assert_not_called()

    def test_capture_then_replay_refreshes_kv_and_all_distinct_outputs(self):
        def exercise(runtime):
            compiled = _FakeCompiledL(runtime)
            graph = Pi05CompiledLGraph(
                compiled, types.SimpleNamespace(), torch.device("cpu")
            )
            mask = torch.ones(1, 4)
            position_ids = torch.arange(4).reshape(1, 4)
            first = torch.arange(4, dtype=torch.float32).reshape(1, 4)
            graph.run(first, mask, position_ids)

            self.assertEqual(graph.capture_count, 1)
            self.assertEqual(graph.replay_count, 0)
            self.assertEqual(compiled.calls, 1 + graph.warmup_iters + 1)
            self.assertEqual(
                len({output.data_ptr() for output in compiled.outputs}), 18
            )

            second = first + 10
            graph.run(second, mask, position_ids)
            expected = second + mask + position_ids
            self.assertTrue(torch.equal(compiled.kv, expected))
            for layer_idx, output in enumerate(compiled.outputs):
                self.assertTrue(torch.equal(output, expected + layer_idx))
            self.assertEqual(graph.replay_count, 1)
            self.assertEqual(graph.mask_copy_count, 0)
            self.assertEqual(graph.position_copy_count, 0)
            return graph, mask, position_ids, second

        runtime, (graph, mask, position_ids, second) = self._run_with_fake_cuda(
            exercise
        )
        self.assertEqual(len(runtime.graphs), 1)

        # The same source object is only skippable while its mutation version is
        # unchanged. A mutation forces the fixed-address static buffer to refresh.
        runtime2 = _FakeCudaRuntime()
        patches = runtime2.patches()
        for patcher in patches:
            patcher.start()
        try:
            mask.add_(2)
            graph.run(second, mask, position_ids)
            self.assertEqual(graph.mask_copy_count, 1)
            self.assertEqual(graph.position_copy_count, 0)
        finally:
            for patcher in reversed(patches):
                patcher.stop()

    def test_shape_change_synchronizes_and_recaptures(self):
        def exercise(runtime):
            compiled = _FakeCompiledL(runtime)
            graph = Pi05CompiledLGraph(compiled, object(), "cpu")
            graph.run(torch.ones(1, 4), torch.ones(1, 4), torch.arange(4)[None])
            graph.run(torch.ones(1, 5), torch.ones(1, 5), torch.arange(5)[None])
            self.assertEqual(graph.capture_count, 2)
            self.assertEqual(tuple(graph.prefix_embs_static.shape), (1, 5))
            self.assertGreaterEqual(runtime.syncs, 3)

        runtime, _ = self._run_with_fake_cuda(exercise)
        self.assertEqual(len(runtime.graphs), 2)

    def test_execution_signature_change_synchronizes_and_recaptures(self):
        def exercise(runtime):
            compiled = _FakeCompiledL(runtime)
            graph = Pi05CompiledLGraph(
                compiled,
                object(),
                "cpu",
                execution_signature=("fi_split_kv_l", "off"),
            )
            args = (torch.ones(1, 4), torch.ones(1, 4), torch.arange(4)[None])
            graph.run(*args)
            first_signature = graph.signature
            graph.execution_signature = ("fi_split_kv_l", "nosplit")
            graph.run(*args)
            self.assertNotEqual(graph.signature, first_signature)
            self.assertEqual(graph.capture_count, 2)
            self.assertGreaterEqual(runtime.syncs, 3)

        runtime, _ = self._run_with_fake_cuda(exercise)
        self.assertEqual(len(runtime.graphs), 2)

    def test_kv_address_change_recaptures_even_when_input_shape_is_fixed(self):
        def exercise(runtime):
            compiled = _FakeCompiledL(runtime)
            kv = types.SimpleNamespace(
                key_cache=[torch.zeros(1, 4)],
                value_cache=[torch.zeros(1, 4)],
            )
            graph = Pi05CompiledLGraph(compiled, kv, "cpu")
            args = (torch.ones(1, 4), torch.ones(1, 4), torch.arange(4)[None])
            graph.run(*args)
            old_pointer = kv.key_cache[0].data_ptr()
            kv.key_cache[0] = torch.empty(2, 4)[1:2]
            self.assertNotEqual(kv.key_cache[0].data_ptr(), old_pointer)
            graph.run(*args)
            self.assertEqual(graph.capture_count, 2)

        runtime, _ = self._run_with_fake_cuda(exercise)
        self.assertEqual(len(runtime.graphs), 2)

    def test_capture_failure_falls_back_once_per_signature_and_retries_new_shape(self):
        class FailingGraph:
            instances = 0

            def __init__(
                self, compiled_l, kv, device, *, execution_signature=None
            ):
                del compiled_l, kv, device, execution_signature
                type(self).instances += 1

            @staticmethod
            def signature_for(
                *tensors, kv=None, execution_signature=None
            ):
                del kv
                return (
                    tuple(tuple(t.shape) for t in tensors),
                    execution_signature,
                )

            def run(self, *args):
                del args
                raise RuntimeError("mock capture rejected")

        calls = []

        def compiled(*args):
            calls.append(tuple(tuple(t.shape) for t in args))

        owner = object.__new__(Pi05Compiled)
        owner._compiled_L = compiled
        owner.device = torch.device("cuda")
        owner.prefix_len = 4
        owner.kv = types.SimpleNamespace(_actual_seq_len=0)
        owner._l_outer_graph = None
        owner._l_outer_graph_failed_sig = None
        owner._l_outer_graph_warned = set()

        with mock.patch.dict(
            os.environ, {"ENGINETAILOR_PI05_L_OUTER_GRAPH": "1"}
        ), mock.patch(
            "enginetailor.models.pi05.graph_l.Pi05CompiledLGraph", FailingGraph
        ), mock.patch("builtins.print"):
            args4 = (torch.ones(1, 4), torch.ones(1, 4), torch.ones(1, 4))
            owner._run_lprefix(*args4)
            owner._run_lprefix(*args4)
            args5 = (torch.ones(1, 5), torch.ones(1, 5), torch.ones(1, 5))
            owner._run_lprefix(*args5)

        self.assertEqual(FailingGraph.instances, 2)
        self.assertEqual(len(calls), 3)
        self.assertEqual(owner.kv._actual_seq_len, 4)

    def test_replay_failure_falls_back_to_direct_and_disables_same_contract(self):
        class ReplayFailingGraph:
            instances = 0

            def __init__(
                self, compiled_l, kv, device, *, execution_signature=None
            ):
                del compiled_l, kv, device, execution_signature
                type(self).instances += 1
                self.calls = 0

            @staticmethod
            def signature_for(
                *tensors, kv=None, execution_signature=None
            ):
                del kv
                return (
                    tuple(tuple(t.shape) for t in tensors),
                    execution_signature,
                )

            def run(self, *args):
                del args
                self.calls += 1
                if self.calls > 1:
                    raise RuntimeError("mock replay rejected")

        compiled = mock.Mock()
        owner = object.__new__(Pi05Compiled)
        owner._compiled_L = compiled
        owner.device = torch.device("cuda")
        owner.prefix_len = 4
        owner.kv = types.SimpleNamespace(_actual_seq_len=0)
        owner._l_outer_graph = None
        owner._l_outer_graph_failed_sig = None
        owner._l_outer_graph_warned = set()
        args = (torch.ones(1, 4),) * 3

        with mock.patch.dict(
            os.environ, {"ENGINETAILOR_PI05_L_OUTER_GRAPH": "1"}
        ), mock.patch(
            "enginetailor.models.pi05.graph_l.Pi05CompiledLGraph", ReplayFailingGraph
        ), mock.patch("builtins.print"):
            owner._run_lprefix(*args)
            owner._run_lprefix(*args)
            owner._run_lprefix(*args)

        self.assertEqual(ReplayFailingGraph.instances, 1)
        self.assertEqual(compiled.call_count, 2)

    def test_strict_capture_failure_raises_without_direct_fallback(self):
        class FailingGraph:
            def __init__(self, *args, **kwargs):
                del args, kwargs

            @staticmethod
            def signature_for(
                *tensors, kv=None, execution_signature=None
            ):
                del kv
                return (
                    tuple(tuple(t.shape) for t in tensors),
                    execution_signature,
                )

            def run(self, *args):
                del args
                raise RuntimeError("strict capture rejected")

        compiled = mock.Mock()
        owner = object.__new__(Pi05Compiled)
        owner._compiled_L = compiled
        owner.device = torch.device("cuda")
        owner.prefix_len = 4
        owner.kv = types.SimpleNamespace(_actual_seq_len=0)
        owner._l_outer_graph = None
        owner._l_outer_graph_failed_sig = None
        owner._l_outer_graph_warned = set()
        args = (torch.ones(1, 4),) * 3

        with mock.patch.dict(
            os.environ,
            {
                "ENGINETAILOR_PI05_L_OUTER_GRAPH": "1",
                "ENGINETAILOR_PI05_L_OUTER_GRAPH_STRICT": "1",
            },
        ), mock.patch("enginetailor.models.pi05.graph_l.Pi05CompiledLGraph", FailingGraph):
            with self.assertRaisesRegex(RuntimeError, "strict capture rejected"):
                owner._run_lprefix(*args)
        compiled.assert_not_called()

    def test_cpu_and_negative_control_route_never_reaches_outer_graph(self):
        owner = object.__new__(Pi05Compiled)
        owner._compiled_L = mock.Mock()
        owner.device = torch.device("cpu")
        owner.prefix_len = 4
        owner.kv = types.SimpleNamespace(_actual_seq_len=0)
        owner._l_outer_graph = None
        owner._l_outer_graph_failed_sig = None
        owner._l_outer_graph_warned = set()
        args = (torch.ones(1, 4),) * 3
        with mock.patch.dict(
            os.environ, {"ENGINETAILOR_PI05_L_OUTER_GRAPH": "1"}
        ), mock.patch("enginetailor.models.pi05.graph_l.Pi05CompiledLGraph") as graph_cls:
            owner._run_lprefix(*args)
        owner._compiled_L.assert_called_once_with(*args)
        graph_cls.assert_not_called()

        source = inspect.getsource(candidate_runtime.forward_candidate)
        self.assertIn("break_stage is None", source)
        self.assertIn('device.type == "cuda"', source)


if __name__ == "__main__":
    unittest.main()
