"""
Custom loader for SAM-based models (SAM, MedSAM, LVM-Med).

These models use the segment_anything library and require special loading logic:
- SAM/MedSAM: Full SAM model checkpoint with 'image_encoder.' prefix
- LVM-Med: Encoder-only checkpoint without prefix
"""

import os
import sys
import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from typing import Any, Dict, Optional, Union, List
from PIL import Image

from .model_loader import register_custom_loader

# Flag for lazy import
_segment_anything_imported = False


def _ensure_segment_anything():
    """Ensure segment_anything module is available."""
    global _segment_anything_imported
    if not _segment_anything_imported:
        # Add source path to sys.path
        source_path = Path(__file__).parent.parent / "feature_extractors" / "source"
        if str(source_path) not in sys.path:
            sys.path.insert(0, str(source_path))
        _segment_anything_imported = True


class SAMProcessor:
    """
    Image processor for SAM-based models.
    Resizes images to 1024x1024 and normalizes pixel values.
    """
    
    def __init__(self, image_size: int = 1024):
        self.image_size = image_size
        # SAM uses ImageNet normalization
        self.pixel_mean = torch.tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1)
        self.pixel_std = torch.tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1)
    
    def __call__(
        self, 
        images: Union[Image.Image, np.ndarray, torch.Tensor, List], 
        return_tensors: str = "pt"
    ) -> Dict[str, torch.Tensor]:
        """
        Preprocess images for SAM models.
        
        Args:
            images: PIL Image, numpy array, tensor, or list of them
            return_tensors: Return format ("pt" for PyTorch tensors)
            
        Returns:
            Dict with 'pixel_values' tensor of shape (B, 3, 1024, 1024)
        """
        if not isinstance(images, list):
            images = [images]
        
        processed = []
        for img in images:
            # Convert to tensor
            if isinstance(img, Image.Image):
                img = np.array(img)
            if isinstance(img, np.ndarray):
                img = torch.from_numpy(img).float()
                # Handle grayscale
                if img.ndim == 2:
                    img = img.unsqueeze(-1).repeat(1, 1, 3)
                # Handle RGBA
                if img.shape[-1] == 4:
                    img = img[..., :3]
                # HWC -> CHW
                if img.shape[-1] == 3:
                    img = img.permute(2, 0, 1)
            
            # Ensure float tensor
            if img.dtype != torch.float32:
                img = img.float()
            
            # Add batch dimension if needed
            if img.ndim == 3:
                img = img.unsqueeze(0)
            
            # Resize to target size
            img = F.interpolate(
                img, 
                size=(self.image_size, self.image_size), 
                mode='bilinear', 
                align_corners=False
            )
            
            # Normalize (SAM expects pixel values in [0, 255] range, then normalized)
            # If input is already in [0, 1], scale to [0, 255]
            if img.max() <= 1.0:
                img = img * 255.0
            
            # Apply ImageNet normalization
            img = (img - self.pixel_mean) / self.pixel_std
            
            processed.append(img.squeeze(0))
        
        pixel_values = torch.stack(processed)
        return {"pixel_values": pixel_values}
    
    def preprocess(self, images, return_tensors="pt"):
        """Alias for __call__ for compatibility."""
        return self(images, return_tensors)

@register_custom_loader("medsam")
@register_custom_loader("sam")
def load_sam_model(
    config: Any, 
    local_path: Optional[Path], 
    device: str
) -> Dict[str, Any]:
    """
    Load SAM/MedSAM full model and extract image_encoder.
    
    These models have checkpoint_type: "full" with weights containing
    'image_encoder.' prefix.
    
    Args:
        config: ModelConfig object with model configuration
        local_path: Path to local checkpoint directory
        device: Device to load model on
        
    Returns:
        Dict containing 'model', 'vision_encoder', 'processor', 'from_cache'
    """
    _ensure_segment_anything()
    from segment_anything import sam_model_registry
    
    # Get checkpoint file from path_config (not path)
    path_config = getattr(config, "path_config", {}) or {}
    checkpoint_file = path_config.get("checkpoint_file", "model.pth")
    arch = getattr(config, "arch", None) or "vit_b"
    
    if local_path:
        checkpoint_path = Path(local_path) / checkpoint_file
    else:
        raise ValueError("local_path is required for SAM models")
    
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"SAM checkpoint not found: {checkpoint_path}")
    
    print(f"Loading SAM model from: {checkpoint_path}")
    print(f"  Architecture: {arch}")
    
    # Load full SAM model
    sam = sam_model_registry[arch](checkpoint=str(checkpoint_path))
    
    # Extract image encoder
    vision_encoder = sam.image_encoder.to(device).eval()
    
    # Create processor
    image_size = getattr(config, "image_size", 1024)
    processor = SAMProcessor(image_size=image_size)
    
    return {
        "model": sam,
        "vision_encoder": vision_encoder,
        "processor": processor,
        "from_cache": True,
    }


@register_custom_loader("lvmmed")
def load_lvmmed_model(
    config: Any, 
    local_path: Optional[Path], 
    device: str
) -> Dict[str, Any]:
    """
    Load LVM-Med encoder-only model.
    
    LVM-Med has checkpoint_type: "encoder_only" with weights NOT containing
    'image_encoder.' prefix. Use our_vit to create the encoder.
    
    Args:
        config: ModelConfig object with model configuration
        local_path: Path to local checkpoint directory
        device: Device to load model on
        
    Returns:
        Dict containing 'model', 'vision_encoder', 'processor', 'from_cache'
    """
    _ensure_segment_anything()
    from segment_anything import our_vit
    
    # Get checkpoint file from path_config (not path)
    path_config = getattr(config, "path_config", {}) or {}
    checkpoint_file = path_config.get("checkpoint_file", "lvmmed_vit.pth")
    arch = getattr(config, "arch", None) or "vit_encoder_b"
    
    if local_path:
        checkpoint_path = Path(local_path) / checkpoint_file
    else:
        raise ValueError("local_path is required for LVM-Med models")
    
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"LVM-Med checkpoint not found: {checkpoint_path}")
    
    print(f"Loading LVM-Med encoder from: {checkpoint_path}")
    print(f"  Architecture: {arch}")
    
    # Create encoder using our_vit
    vision_encoder = our_vit.__dict__[arch]()
    
    # Load weights
    weight = torch.load(checkpoint_path, map_location='cpu')
    vision_encoder.load_state_dict(weight)
    
    vision_encoder = vision_encoder.to(device).eval()
    
    # Create processor
    image_size = getattr(config, "image_size", 1024)
    processor = SAMProcessor(image_size=image_size)
    
    return {
        "model": None,  # LVM-Med doesn't have a full model
        "vision_encoder": vision_encoder,
        "processor": processor,
        "from_cache": True,
    }


@register_custom_loader("sam2")
def load_sam2_model(config, local_path, device):

    # 1. 动态添加源码路径
    _ensure_segment_anything()
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor


    print(f"load_sam2_model {config=}")
    print(f"load_sam2_model {local_path=}")

    # 2. 获取配置文件和权重路径
    # config_file 应该相对于 sam2 源码根目录或绝对路径
    image_size = getattr(config, "image_size", 1024)

    path_config = getattr(config, "path_config", {}) or {}
    checkpoint_file = path_config.get("checkpoint_file", None)
    sam2_cfg = path_config.get("config_file")

    if local_path:
        checkpoint_path = Path(local_path) / checkpoint_file
    else:
        raise ValueError("local_path is required for sam2/medsam2 models")

    print(f"load_sam2_model {checkpoint_path=}")

    # 3. 构建模型
    model = build_sam2(sam2_cfg, str(checkpoint_path), device=device)
    predictor = SAM2ImagePredictor(model)


    return {
        "model": predictor,
        "vision_encoder": None,
        "processor": None, # SAM2 通常手动处理 Resize
        "from_cache": True
    }







# =============================================================================
# Utility functions for SAM-based models
# =============================================================================

def get_sam_embedding(
    vision_encoder: torch.nn.Module,
    processor: SAMProcessor,
    image: Union[Image.Image, np.ndarray, torch.Tensor],
    device: str = "cuda"
) -> torch.Tensor:
    """
    Get image embedding from a SAM-based encoder.
    
    Args:
        vision_encoder: SAM image encoder
        processor: SAMProcessor instance
        image: Input image
        device: Device for computation
        
    Returns:
        Image embedding tensor of shape (1, 256, 64, 64)
    """
    # Preprocess
    inputs = processor(image)
    pixel_values = inputs["pixel_values"].to(device)
    
    # Get embedding
    with torch.no_grad():
        embedding = vision_encoder(pixel_values)
    
    return embedding

