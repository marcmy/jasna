"""Exercise the AMD RF-DETR backbone import without torch distributed support."""

import importlib.abc
import sys

import torch


class BlockFsdp(importlib.abc.MetaPathFinder):
    """Windows ROCm does not ship usable FSDP/distributed_c10d bindings."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(("torch.distributed.fsdp", "torch.distributed._composable.fsdp")):
            raise ImportError(f"Unexpected FSDP import without distributed support: {fullname}")
        return None


def main():
    torch.distributed.is_available = lambda: False
    sys.meta_path.insert(0, BlockFsdp())

    from transformers import AutoBackbone, Dinov2Config
    from rfdetr import RFDETRSegNano  # noqa: F401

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
    assert not any(
        name.startswith(("torch.distributed.fsdp", "torch.distributed._composable.fsdp"))
        for name in sys.modules
    )


if __name__ == "__main__":
    main()
