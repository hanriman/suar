import torch
from torch import nn
from transformers import ViTConfig, ViTModel


VIT_SIZE_CONFIGS = {
    "tiny": {"hidden_size": 192, "num_hidden_layers": 12, "num_attention_heads": 3},
    "small": {"hidden_size": 384, "num_hidden_layers": 12, "num_attention_heads": 6},
    "base": {"hidden_size": 768, "num_hidden_layers": 12, "num_attention_heads": 12},
    "large": {"hidden_size": 1024, "num_hidden_layers": 24, "num_attention_heads": 16},
    "huge": {"hidden_size": 1280, "num_hidden_layers": 32, "num_attention_heads": 16},
}


DEFAULT_VIT_ENCODE_CHUNK_SIZE = 128


def _resolve_grad_checkpointing(grad_checkpointing: bool | str) -> bool:
    if isinstance(grad_checkpointing, bool):
        return grad_checkpointing
    mode = str(grad_checkpointing).lower()
    if mode in ("true", "1", "yes", "on"):
        return True
    if mode in ("false", "0", "no", "off", "none"):
        return False
    if mode == "auto":
        if not torch.cuda.is_available():
            return False
        total_bytes = torch.cuda.get_device_properties(0).total_memory
        # Keep checkpointing off on 80 GB A100/H100; enable on <= 40 GB (A100-40G, L4-24G, T4-15G).
        return total_bytes < int(60 * (1024**3))
    raise ValueError(
        f"Unsupported grad_checkpointing={grad_checkpointing!r}; expected auto, true, or false."
    )


def resolve_vit_encode_chunk_size(
    encode_chunk_size: int | bool | str | None,
    grad_checkpointing: bool | str,
) -> tuple[int | None, bool | str]:
    """Resolve outer chunk-checkpointing size and avoid nested ViT layer checkpointing."""
    gc_enabled = _resolve_grad_checkpointing(grad_checkpointing)
    if encode_chunk_size is None or isinstance(encode_chunk_size, bool):
        if encode_chunk_size is True:
            mode = "auto"
        else:
            return None, grad_checkpointing
    else:
        mode = str(encode_chunk_size).lower()

    if mode in ("none", "false", "0", "off"):
        return None, grad_checkpointing
    if mode == "auto":
        if gc_enabled:
            return DEFAULT_VIT_ENCODE_CHUNK_SIZE, False
        return None, False

    chunk_size = int(encode_chunk_size)
    if chunk_size <= 0:
        return None, grad_checkpointing
    if str(grad_checkpointing).lower() == "auto":
        return chunk_size, False
    return chunk_size, grad_checkpointing


def create_hf_vit(
    size: str = "tiny",
    patch_size: int = 16,
    image_size: int = 224,
    use_mask_token: bool = False,
    grad_checkpointing: bool | str = False,
    **kwargs,
) -> nn.Module:
    if size not in VIT_SIZE_CONFIGS:
        raise ValueError(
            f"Invalid size '{size}'. Choose from {list(VIT_SIZE_CONFIGS.keys())}"
        )

    config_params = dict(VIT_SIZE_CONFIGS[size])
    config_params["intermediate_size"] = config_params["hidden_size"] * 4
    config_params["image_size"] = image_size
    config_params["patch_size"] = patch_size
    config_params.update(kwargs)

    config = ViTConfig(**config_params)
    model = ViTModel(
        config,
        add_pooling_layer=False,
        use_mask_token=use_mask_token,
    )

    if _resolve_grad_checkpointing(grad_checkpointing):
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

    model.config.interpolate_pos_encoding = True
    return model
