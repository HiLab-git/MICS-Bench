# MICS feature extractor factory.
"""
Factory for creating feature extractors.
"""

from typing import Dict, Optional, List, Any
from .base import BaseFeatureExtractor
from .unified_extractor import UnifiedFeatureExtractor
from .config import ModelRegistry


class FeatureExtractorFactory:
    """Factory for creating feature extractors."""
    
    @classmethod
    def create(
        cls,
        model_name: str,
        model_cfg_filename: str,
        config: Optional[Dict[str, Any]] = None,
        device: str = "cuda",
        **kwargs
    ) -> BaseFeatureExtractor:
        """Create a feature extractor."""
        config = config or {}
        config.update(kwargs)
        config['device'] = device
        return UnifiedFeatureExtractor(model_name, model_cfg_filename, **config)
    
    @classmethod
    def list_available(cls, category: Optional[str] = None, family: Optional[str] = None) -> List[str]:
        """List available models."""
        return ModelRegistry.list_models(category=category, family=family)
    
    @classmethod
    def list_local(cls) -> List[str]:
        """List models with local checkpoints."""
        return ModelRegistry.list_available_local()
    
    @classmethod
    def list_families(cls) -> List[str]:
        """List model families."""
        return ModelRegistry.list_families()
    
    @classmethod
    def get_model_info(cls, model_name: str, model_cfg_filename: str) -> Dict[str, Any]:
        """Get model info."""
        return UnifiedFeatureExtractor.get_model_info(model_name, model_cfg_filename)


def create_extractor(model_name: str,model_cfg_filename: str, **kwargs) -> BaseFeatureExtractor:
    """Convenience function to create extractor."""
    return FeatureExtractorFactory.create(model_name, model_cfg_filename, **kwargs)