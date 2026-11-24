"""
Model loading utilities with local checkpoint fallback and custom loader support.
"""

import os
import torch
import json
from typing import Dict, Optional, Tuple, Union, Any, List, Callable
from pathlib import Path

# Registry for custom loaders
CUSTOM_LOADERS: Dict[str, Callable] = {}

def register_custom_loader(name: str):
    """Decorator to register a custom model loader."""
    def decorator(func):
        CUSTOM_LOADERS[name] = func
        return func
    return decorator

def try_load_local_checkpoint(model_name: str, checkpoint_dir: Path) -> Optional[Dict]:
    """Try to load model from local checkpoint files."""
    checkpoint_dir = Path(checkpoint_dir)
    
    if not checkpoint_dir.exists():
        return None

    try:
        import safetensors.torch
        safetensor_path = checkpoint_dir / "model.safetensors"
        if safetensor_path.exists():
            print(f"Loading from safetensors: {safetensor_path}")
            return safetensors.torch.load_file(safetensor_path, device="cpu")

        index_path = checkpoint_dir / "model.safetensors.index.json"
        if index_path.exists():
            with open(index_path, 'r') as f:
                index = json.load(f)
            state_dict = {}
            # This is a simplified loading for sharded safetensors
            # In practice, transformers library handles this better
            print(f"Detected sharded safetensors at {checkpoint_dir}. Use transformers loader for best results.")
            return None 
    except ImportError:
        pass

    for ext in ['.pt', '.pth', '.bin']:
        checkpoint_path = checkpoint_dir / f"model{ext}"
        if checkpoint_path.exists():
            print(f"Loading from {ext} file: {checkpoint_path}")
            return torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    pytorch_bin = checkpoint_dir / "pytorch_model.bin"
    if pytorch_bin.exists():
        print(f"Loading from pytorch_model.bin: {pytorch_bin}")
        return torch.load(pytorch_bin, map_location="cpu", weights_only=False)

    return None

def load_custom_model(
    model_name: str,
    config: Any,
    local_path: Optional[Path] = None,
    device: str = "cuda"
) -> Dict[str, Any]:
    """
    Load a model using a registered custom loader.
    
    Args:
        model_name: Name of the model
        config: ModelConfig object
        local_path: Path to local checkpoint (optional)
        device: Device to load model on
        
    Returns:
        Dict containing 'model', 'processor', 'vision_encoder' (optional), 'from_cache'
    """
    # 1. Check for loader registered by model name
    if model_name in CUSTOM_LOADERS:
        print(f"Using custom loader for model: {model_name}")
        return CUSTOM_LOADERS[model_name](config, local_path, device)
    
    # 2. Check for loader registered by family
    if config.family in CUSTOM_LOADERS:
        print(f"Using custom loader for family: {config.family}")
        return CUSTOM_LOADERS[config.family](config, local_path, device)
        
    # 3. Check for loader registered by specific custom key in config (if any)
    # (Assuming config might have a custom_loader_name field in future)
    
    raise ValueError(f"No custom loader found for {model_name} (family: {config.family}). "
                     f"Registered custom loaders: {list(CUSTOM_LOADERS.keys())}")

# =============================================================================
# Example Custom Loaders
# =============================================================================

# Example: How to register a custom loader
# @register_custom_loader("my_custom_family")
# def load_my_custom_model(config, local_path, device):
#     model = MyModel(config.feature_dim)
#     if local_path:
#         state_dict = try_load_local_checkpoint(config.model_id, local_path)
#         if state_dict:
#             model.load_state_dict(state_dict)
#     model.to(device)
#     return {"model": model, "processor": None}


# =============================================================================
# Import custom loaders to register them
# =============================================================================

# SAM-based models (SAM, MedSAM, LVM-Med)
try:
    from . import sam_loader  # Registers "sam" and "lvmmed" loaders
except ImportError as e:
    import warnings
    warnings.warn(f"SAM loader not available: {e}")
