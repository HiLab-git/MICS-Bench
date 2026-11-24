# MICS feature extractor base classes.
import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from typing import Dict, Optional, Tuple, Union, List


class BaseFeatureExtractor(nn.Module, ABC):
    """
    Base class for all feature extractors.
    
    All feature extractors should inherit from this class and implement
    the forward method and required properties.
    """
    
    def __init__(
        self,
        model_name: str,
        pretrained: bool = True,
        device: str = "cuda",
        freeze_backbone: bool = True
    ):
        super().__init__()
        self.model_name = model_name
        self.pretrained = pretrained
        self.device = device
        self.freeze_backbone = freeze_backbone
        self._feature_dim: Optional[int] = None
        self._input_size: Optional[Tuple[int, int]] = None
        self._patch_size: Optional[int] = None
        self._from_cache: Optional[bool] = None
        
    @property
    def feature_dim(self) -> int:
        """Return the feature dimension of the backbone."""
        if self._feature_dim is None:
            raise ValueError("Feature dimension not set. Please initialize the model first.")
        return self._feature_dim
    
    @property
    def input_size(self) -> Tuple[int, int]:
        """Return the expected input size (H, W)."""
        if self._input_size is None:
            return (224, 224)  # Default
        return self._input_size
    
    @property
    def patch_size(self) -> int:
        """Return the patch size for ViT-based models."""
        if self._patch_size is None:
            return 14  # Default for most ViT models
        return self._patch_size
    
    @property
    def spatial_size(self) -> Tuple[int, int]:
        """Return the spatial size of feature maps."""
        h = self.input_size[0] // self.patch_size
        w = self.input_size[1] // self.patch_size
        return (h, w)
    
    @property
    def from_cache(self) -> Optional[bool]:
        """Return whether the model was loaded from cache."""
        return self._from_cache
    
    @abstractmethod
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Extract features from images.
        
        Args:
            images: Input images [B, C, H, W]
            
        Returns:
            features: Extracted features [B, feature_dim, h, w]
        """
        pass
    
    def extract_patch_tokens(self, images: torch.Tensor) -> torch.Tensor:
        """
        Extract patch tokens (excluding CLS token if present).
        
        Args:
            images: Input images [B, C, H, W]
            
        Returns:
            patch_tokens: [B, num_patches, feature_dim]
        """
        # Default implementation: use forward and reshape
        features = self.forward(images)  # [B, C, h, w]
        B, C, h, w = features.shape
        patch_tokens = features.flatten(2).transpose(1, 2)  # [B, h*w, C]
        return patch_tokens
    
    def get_cls_token(self, images: torch.Tensor) -> torch.Tensor:
        """
        Extract CLS token if available.
        
        Args:
            images: Input images [B, C, H, W]
            
        Returns:
            cls_token: CLS token [B, feature_dim]
        """
        raise NotImplementedError("CLS token extraction not implemented for this model.")
    
    def preprocess(self, images: torch.Tensor) -> torch.Tensor:
        """
        Preprocess images before feature extraction.
        Default implementation assumes images are already normalized.
        
        Args:
            images: Input images [B, C, H, W] in range [0, 1]
            
        Returns:
            Preprocessed images
        """
        return images
    
    def freeze(self):
        """Freeze all parameters."""
        for param in self.parameters():
            param.requires_grad = False
        self.freeze_backbone = True
            
    def unfreeze(self):
        """Unfreeze all parameters."""
        for param in self.parameters():
            param.requires_grad = True
        self.freeze_backbone = False
            
    def get_info(self) -> Dict:
        """Get model information."""
        return {
            "model_name": self.model_name,
            "feature_dim": self.feature_dim,
            "input_size": self.input_size,
            "patch_size": self.patch_size,
            "spatial_size": self.spatial_size,
            "pretrained": self.pretrained,
            "frozen": self.freeze_backbone,
            "from_cache": self._from_cache
        }
    
    def get_intermediate_layers(
        self, 
        images: torch.Tensor, 
        n: int = 1,
        return_class_token: bool = False
    ) -> Union[List[torch.Tensor], Tuple[List[torch.Tensor], torch.Tensor]]:
        """
        Get features from intermediate layers.
        
        Args:
            images: Input images [B, C, H, W]
            n: Number of last layers to return
            return_class_token: Whether to return class token
            
        Returns:
            List of feature tensors from intermediate layers
            (optional) Class token
        """
        raise NotImplementedError("Intermediate layer extraction not implemented for this model.")