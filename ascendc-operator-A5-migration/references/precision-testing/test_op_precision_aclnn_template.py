#!/usr/bin/env python3
"""
Precision evaluation for {{OP_NAME}} operator on ascend950.
Uses aclnn interface for operator invocation.

Template placeholders (replace before use):
  {{OP_NAME}}             -> operator name, e.g. acosh
  {{ACLLNN_CALL}}         -> aclnn invocation expr using `x`, e.g. torch.ops.aclnn.AclnnAcosh(x)
  {{CPU_REF}}             -> CPU reference expr using `x` and `dtype`, e.g. torch.acosh(x.cpu().float()).to(dtype)
  {{SUPPORTED_DTYPES}}    -> dtype list, e.g. [torch.float16, torch.float32]
  {{INPUT_LOW}}           -> domain lower bound for random input, e.g. 1.0
  {{INPUT_HIGH}}          -> domain upper bound for random input, e.g. 11.0
  {{TEST_SHAPES}}         -> list of (category, description, shape) tuples
  {{BOUNDARY_VALUES}}     -> list of (description, scalar_value) tuples for boundary tests
"""

import torch
import torch_npu
import pytest

SUPPORTED_DTYPES = {{SUPPORTED_DTYPES}}

THRESHOLD = {
    torch.float32:       2**-13,
    torch.float16:       2**-10,
    torch.bfloat16:      2**-7,
    torch.float8_e4m3fn: 2**-3,
    torch.float8_e5m2:   2**-2,
}

TEST_SHAPES = {{TEST_SHAPES}}

BOUNDARY_VALUES = {{BOUNDARY_VALUES}}

BOUNDARY_SHAPE = (1024,)


def is_npu_available():
    try:
        return torch.npu.is_available()
    except Exception:
        return False


@pytest.fixture(scope="module")
def device():
    if not is_npu_available():
        pytest.skip("NPU not available")
    return torch.device("npu:0")


def _make_random(shape, dtype, device):
    x = torch.rand(shape, dtype=torch.float32, device=device) * ({{INPUT_HIGH}} - {{INPUT_LOW}}) + {{INPUT_LOW}}
    return x.to(dtype)


def _make_constant(shape, value, dtype, device):
    return torch.full(shape, value, dtype=dtype, device=device)


class TestRegularShapes:

    @pytest.mark.parametrize("dtype", SUPPORTED_DTYPES)
    @pytest.mark.parametrize(
        "cat,desc,shape", TEST_SHAPES, ids=[f"{c}-{d}" for c, d, _ in TEST_SHAPES]
    )
    def test_shape(self, device, cat, desc, shape, dtype):
        thresh = THRESHOLD.get(dtype, 2**-10)
        x = _make_random(shape, dtype, device)
        npu_result = {{ACLLNN_CALL}}
        cpu_ref = {{CPU_REF}}
        npu_f = npu_result.cpu().float()
        ref_f = cpu_ref.float()
        rel_err = (npu_f - ref_f).abs() / (ref_f.abs() + 1e-7)
        mere = rel_err.mean().item()
        mare = rel_err.max().item()
        assert mere < thresh and mare < 10 * thresh, \
            f"[{cat}] {desc} dtype={dtype} MERE={mere:.2e}(thr={thresh:.2e}) MARE={mare:.2e}(thr={10*thresh:.2e})"


class TestBoundaryValues:

    @pytest.mark.parametrize("dtype", SUPPORTED_DTYPES)
    @pytest.mark.parametrize(
        "desc,value", BOUNDARY_VALUES, ids=[d for d, _ in BOUNDARY_VALUES]
    )
    def test_boundary(self, device, desc, value, dtype):
        thresh = THRESHOLD.get(dtype, 2**-10)
        x = _make_constant(BOUNDARY_SHAPE, value, dtype, device)
        npu_result = {{ACLLNN_CALL}}
        cpu_ref = {{CPU_REF}}
        npu_f = npu_result.cpu().float()
        ref_f = cpu_ref.float()
        rel_err = (npu_f - ref_f).abs() / (ref_f.abs() + 1e-7)
        mere = rel_err.mean().item()
        mare = rel_err.max().item()
        assert mere < thresh and mare < 10 * thresh, \
            f"[Boundary] {desc} dtype={dtype} MERE={mere:.2e}(thr={thresh:.2e}) MARE={mare:.2e}(thr={10*thresh:.2e})"
