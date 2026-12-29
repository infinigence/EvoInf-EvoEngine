"""Pins the Muse Glimmer affine-Q4 gs64 facts the gate is calibrated against.

These assertions are why the gate's bar is trustworthy: they fix the packing
layout, measure the faithful band, and prove the negative control's margin. They
read the released checkpoint and skip when it is absent, so the suite stays
runnable on a machine without the weights.
"""

from __future__ import annotations

import pytest

from enginetailor.models.muse_glimmer import contract, family


@pytest.fixture(scope="module")
def mx():
    return pytest.importorskip("mlx.core")


@pytest.fixture(scope="module")
def workload(mx):
    from enginetailor.models.muse_glimmer import workload
    return workload


@pytest.fixture(scope="module")
def gate_proj_tensors(workload):
    try:
        directory = workload.checkpoint_dir()
    except RuntimeError:
        pytest.skip("Muse Glimmer checkpoint not present")
    return workload.load_projection(directory, "gate_proj")


def _decode(mx, workload, codes, scales, biases):
    rows = scales.shape[0]
    groups = scales.shape[1]
    return (
        codes.reshape(rows, groups, workload.GROUP_SIZE).astype(mx.float32)
        * scales.astype(mx.float32).reshape(rows, groups, 1)
        + biases.astype(mx.float32).reshape(rows, groups, 1)
    ).reshape(rows, -1)


def _codes(mx, weight, shifts):
    return mx.stack(
        [((weight >> shift) & 0xF).astype(mx.int32) for shift in shifts], axis=-1
    ).reshape(weight.shape[0], weight.shape[1] * 8)


def test_low_nibble_first_reproduces_mx_dequantize(mx, workload, gate_proj_tensors):
    weight, scales, biases = gate_proj_tensors
    reference = mx.dequantize(weight, scales, biases,
                              group_size=workload.GROUP_SIZE, bits=workload.BITS)
    mine = _decode(mx, workload, _codes(mx, weight, range(0, 32, 4)), scales, biases)
    mx.eval(reference, mine)
    # mx.dequantize returns bf16 and this unpack returns fp32, so the residual is
    # one bf16 rounding of the decoded value, not a layout mismatch.
    assert workload.rel_l2(mine, reference) < 5e-3


def test_high_nibble_first_is_a_different_layout(mx, workload, gate_proj_tensors):
    weight, scales, biases = gate_proj_tensors
    reference = mx.dequantize(weight, scales, biases,
                              group_size=workload.GROUP_SIZE, bits=workload.BITS)
    wrong = _decode(mx, workload, _codes(mx, weight, range(28, -1, -4)), scales, biases)
    mx.eval(reference, wrong)
    assert workload.rel_l2(wrong, reference) > 1.0


def test_faithful_band_sits_below_the_bar(mx, workload, gate_proj_tensors):
    from enginetailor.models.muse_glimmer.variants import stock
    weight, scales, biases = gate_proj_tensors
    mx.random.seed(0)
    x = mx.random.normal((32, weight.shape[1] * 8)).astype(mx.bfloat16)
    mx.eval(x)
    reference = workload.oracle(weight, scales, biases, x)
    actual = stock(x, weight, scales, biases)
    mx.eval(reference, actual)
    measured = workload.rel_l2(actual, reference)
    assert measured <= workload.GATE_REL_L2_MAX
    assert abs(measured - workload.FAITHFUL_REL_L2) / workload.FAITHFUL_REL_L2 < 0.25


def test_poisoned_inputs_are_convicted_by_the_bar(mx, workload, gate_proj_tensors):
    from enginetailor.models.muse_glimmer.variants import stock
    weight, scales, biases = gate_proj_tensors
    mx.random.seed(0)
    x = mx.random.normal((32, weight.shape[1] * 8)).astype(mx.bfloat16)
    mx.eval(x)
    reference = workload.oracle(weight, scales, biases, x)
    poisoned_scales, poisoned_biases = workload.poisoned(scales, biases)
    actual = stock(x, weight, poisoned_scales, poisoned_biases)
    mx.eval(reference, actual)
    measured = workload.rel_l2(actual, reference)
    assert measured >= workload.CONTROL_REL_L2_MIN
    assert abs(measured - workload.NEGATIVE_REL_L2) / workload.NEGATIVE_REL_L2 < 0.5


def test_gate_registration_and_oracle_protection():
    from enginetailor.models._manifest import gates, oracle_specs
    from orchestrate.change_policy import is_whole_file_protected

    directory = "enginetailor/models/muse_glimmer/"
    registered = dict(family.MANIFEST.gates)
    assert set(registered) == {
        "enginetailor.models.muse_glimmer." + name
        for name in ("gate", "decode_gate", "dflash_gate", "apxinf_gate")
    }
    for name in registered:
        assert gates()[name].precisions == frozenset({contract.PRECISION})
        assert is_whole_file_protected(name.replace(".", "/") + ".py")
    assert is_whole_file_protected(directory + "contract.py")
    for filename, function in (
        ("variants.py", "stock"),
        ("decode_variants.py", "stock"),
        ("dflash_variants.py", "reference_settings"),
    ):
        assert not is_whole_file_protected(directory + filename)
        assert function in oracle_specs()[directory + filename]


def test_model_root_accepts_parent_or_named_snapshot(tmp_path, monkeypatch):
    for folder in (tmp_path, tmp_path / contract.MODEL_DIR_NAME):
        monkeypatch.setenv("ENGINETAILOR_MODEL_DIR", str(folder))
        assert contract.model_root() == tmp_path
