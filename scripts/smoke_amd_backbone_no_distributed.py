"""Exercise the AMD RF-DETR backbone import without torch distributed support."""

import argparse
import builtins
from unittest.mock import patch

import torch
import torchvision  # noqa: F401 - initialize the CPU torch import stack before simulation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--native-rocm", action="store_true")
    parser.add_argument("--simulate-no-distributed", action="store_true")
    args = parser.parse_args()
    if args.native_rocm:
        import tomllib
        from pathlib import Path

        pins = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"]["amd"]
        assert torch.version.hip, "Expected the pinned Windows ROCm torch wheel"
        assert f"torch=={torch.__version__}" in pins
        assert f"torchvision=={torchvision.__version__}" in pins
        print(f"ROCm {torch.version.hip}; distributed available: {torch.distributed.is_available()}")
        if not args.simulate_no_distributed:
            check_backbone()
            return

    # CPU torch/torchvision itself can import its available FSDP implementation
    # during initialization. Test the third-party backbone import specifically,
    # including imports satisfied from sys.modules, rather than blocking torch's
    # unrelated internal imports.
    real_import = builtins.__import__

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        caller = (globals or {}).get("__name__", "")
        if caller.startswith(("transformers.", "rfdetr.")) and (
            name.startswith(("torch.distributed.fsdp", "torch.distributed._composable.fsdp"))
            or (name.startswith("torch.distributed") and "fsdp" in (fromlist or ()))
        ):
            raise ImportError(f"Unexpected FSDP import without distributed support: {name}")
        return real_import(name, globals, locals, fromlist, level)

    with (
        patch.object(torch.distributed, "is_available", return_value=False),
        patch("builtins.__import__", side_effect=guarded_import),
    ):
        check_backbone()


def check_backbone():
    from transformers import AutoBackbone, Dinov2Config
    from rfdetr import RFDETRSegNano
    from rfdetr.config import PretrainWeightsCompatibilityWarning  # noqa: F401
    from rfdetr.models.weights import interpolate_position_embeddings  # noqa: F401

    config = Dinov2Config(
        image_size=28,
        patch_size=14,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=64,
        out_features=["stage1"],
    )
    model = AutoBackbone.from_config(config).eval()
    with torch.no_grad():
        outputs = model(pixel_values=torch.zeros(1, 3, 28, 28))
    assert outputs.feature_maps

    # Exercise the same constructor used by Jasna's AMD runner (no checkpoint or GPU).
    wrapper = RFDETRSegNano(num_classes=2, pretrain_weights=None, device="cpu")
    assert wrapper.model.model is not None


if __name__ == "__main__":
    main()
