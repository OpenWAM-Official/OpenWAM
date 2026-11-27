"""The deploy loader stops early on an Intel GPU that reports no FP64 support (Wan needs float64 and complex128)."""

from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from openwam.deploy import model_loader


def _cfg(name):
    return OmegaConf.create({"model": {"video_backbone": {"name": name}}})


@pytest.mark.parametrize("has_fp64", [True, False])
def test_wan_on_xpu_requires_fp64(monkeypatch, has_fp64):
    props = SimpleNamespace(name="Test GPU", has_fp64=has_fp64)
    monkeypatch.setattr(torch.xpu, "get_device_properties", lambda device=None: props, raising=False)
    if has_fp64:
        model_loader._check_xpu_fp64(_cfg("wan22_ti2v_5b"), "xpu:0")
    else:
        with pytest.raises(RuntimeError, match="FP64"):
            model_loader._check_xpu_fp64(_cfg("wan22_ti2v_5b"), "xpu:0")


@pytest.mark.parametrize(
    ("name", "device"), [("wan22_ti2v_5b", "cuda:0"), ("wan21_vace_1_3b", "cpu"), ("cosmos3_edge", "xpu:0")]
)
def test_check_skips_other_devices_and_backbones(monkeypatch, name, device):
    def fail(device=None):
        raise AssertionError("device properties must not be read")

    monkeypatch.setattr(torch.xpu, "get_device_properties", fail, raising=False)
    model_loader._check_xpu_fp64(_cfg(name), device)
