# MICS feature extractor package.
"""Feature extractor exports used by MICS train-free segmentation."""

from .base import BaseFeatureExtractor
from .config import (
    ModelRegistry, 
    ModelConfig, 
    get_model_config, 
    get_checkpoint_path,
    list_available_models,
    list_local_models,
)
from .unified_extractor import UnifiedFeatureExtractor
from .factory import FeatureExtractorFactory, create_extractor
from .universal_icl_model import MICSTrainFreeSegmentationModel

__all__ = [
    # Base
    "BaseFeatureExtractor",
    
    # Config
    "ModelRegistry",
    "ModelConfig", 
    "get_model_config",
    "get_checkpoint_path",
    "list_available_models",
    "list_local_models",
    
    # Extractor
    "UnifiedFeatureExtractor",
    "FeatureExtractorFactory",
    "create_extractor",

    # MICS model wrapper
    "MICSTrainFreeSegmentationModel",
]