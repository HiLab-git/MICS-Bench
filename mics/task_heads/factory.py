# MICS task head factory.
from typing import Dict, Optional

from .base import BaseTaskHead
from .train_free_head import TrainFreeSegmentationHead


class TaskHeadFactory:
    """Factory for the MICS train-free segmentation head."""
    
    HEAD_REGISTRY = {
        'train_free_segmentation': TrainFreeSegmentationHead,
        'tf_seg': TrainFreeSegmentationHead,
    }
    
    @classmethod
    def create(
        cls,
        head_type: str,
        feature_dim: int,
        config: Optional[Dict] = None,
        device: str = "cuda"
    ) -> BaseTaskHead:
        """Create the configured train-free segmentation head."""
        config = config or {}
        config['feature_dim'] = feature_dim
        config['device'] = device
        
        head_type_lower = head_type.lower().replace('-', '_').replace(' ', '_')
        
        if head_type_lower not in cls.HEAD_REGISTRY:
            available = list(cls.HEAD_REGISTRY.keys())
            raise ValueError(
                f"Unknown task head: {head_type}. "
                f"Available heads: {available}"
            )
        
        head_cls = cls.HEAD_REGISTRY[head_type_lower]
        return head_cls(**config)
    
    @classmethod
    def list_available(cls) -> Dict[str, list]:
        """List the supported MICS task heads."""
        return {"train_free_segmentation": list(cls.HEAD_REGISTRY.keys())}