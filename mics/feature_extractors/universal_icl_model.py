# MICS in-context learning model.
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Union, List, Tuple

from .factory import FeatureExtractorFactory
from ..task_heads import TaskHeadFactory


class MICSTrainFreeSegmentationModel(nn.Module):
    """Compose a frozen foundation backbone with the MICS train-free segmentation head."""
    
    def __init__(
        self,
        backbone_name: str,
        model_cfg_filename: str,
        task_head: str,
        backbone_config: Optional[Dict] = None,
        task_head_config: Optional[Dict] = None,
        device: str = "cuda"
    ):
        super().__init__()
        
        self.backbone_name = backbone_name
        self.model_cfg_filename = model_cfg_filename
        self.task_head_name = task_head
        self.device = device
        self.backbone_config = backbone_config or {}
        # Input normalization policy:
        # - "zscore"   : (x - mean) / std (previous default)
        # - "none"     : no normalization here (recommended if backbone has its own processor)
        # - "minmax01" : scale to [0,1] per-tensor
        # - "scale255" : if max>1, divide by 255
        self.input_normalization = str(self.backbone_config.get("input_normalization", "zscore")).lower()
        
        # Initialize feature extractor
        print(f"Initializing backbone: {backbone_name}")
        self.feature_extractor = FeatureExtractorFactory.create(
            backbone_name,
            model_cfg_filename=model_cfg_filename,
            config=backbone_config,
            device=device
        )
        
        # Initialize task head
        print(f"Initializing task head: {task_head}")
        self.task_head_module = TaskHeadFactory.create(
            task_head,
            feature_dim=self.feature_extractor.feature_dim,
            config=task_head_config,
            device=device
        )
        
        self.is_train_free = self.task_head_module.is_train_free
        
        print(f"✓ Initialized MICSTrainFreeSegmentationModel")
        print(f"  Backbone: {backbone_name} (feature_dim={self.feature_extractor.feature_dim})")
        print(f"  Task Head: {task_head} (train_free={self.is_train_free})")
    
    def forward(
        self,
        support_images: torch.Tensor,
        support_labels: torch.Tensor,
        query_images: torch.Tensor,
        return_features: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict]]:
        """Run train-free in-context segmentation for one support/query batch.
        
        Args:
            support_images: Support images 
                - 2D: (B, K, C, H, W) 
                - 3D: (B, K, C, H, W, D)
            support_labels: Support labels
                - Segmentation: (B, K, 1, H, W) or (B, K, H, W)
            query_images: Query images
                - 2D: (B, C, H, W)
                - 3D: (B, C, H, W, D)
            return_features: Whether to return intermediate features
            
        Returns:
            predictions: Query foreground probabilities
            (optional) features: Dict with intermediate features
        """
        support_images, support_labels, query_images = self._handle_3d_input(
            support_images, support_labels, query_images
        )

        # Normalize inputs (previous default is z-score)
        # support_images, query_images = self._normalize_inputs(support_images, query_images)

        original_H, original_W = query_images.shape[-2:]
        
        support_features = self._extract_support_features(support_images)
        query_features = self.feature_extractor(query_images)
        
        # Align spatial dimensions between support and query features
        # This is necessary for models like SAM3 (Hiera) that may produce
        # slightly different output sizes due to internal stride/padding
        support_features, query_features = self._align_feature_sizes(
            support_features, query_features
        )
        
        support_labels_resized = support_labels
        
        predictions = self.task_head_module(
            support_features=support_features,
            support_labels=support_labels_resized,
            query_features=query_features
        )
        
        # Upsample predictions to original image size for segmentation tasks
        if predictions.dim() == 4 and predictions.shape[-2:] != (original_H, original_W):
            predictions = F.interpolate(
                predictions,
                size=(original_H, original_W),
                mode='bilinear',
                align_corners=False
            )
        
        if return_features:
            features = {
                'support_features': support_features,
                'query_features': query_features
            }
            return predictions, features
        
        return predictions
    
    def predict_from_features(
        self,
        support_features: torch.Tensor,   # [1, K, C, h, w]
        support_labels: torch.Tensor,      # [1, K, H, W]
        query_features: torch.Tensor,      # [1, C, h, w]
    ) -> torch.Tensor:
        """
        Run task head on pre-extracted features; upsample to support_labels spatial size.
        
        Args:
            support_features: [1, K, C, h, w] Pre-extracted support features
            support_labels: [1, K, H, W] Support labels (determines output size)
            query_features: [1, C, h, w] Pre-extracted query features
            
        Returns:
            predictions: [1, 1, H, W] Task predictions at support_labels spatial size
        """
        H, W = support_labels.shape[-2:]
        predictions = self.task_head_module(
            support_features=support_features,
            support_labels=support_labels,
            query_features=query_features,
        )
        if predictions.dim() == 4 and predictions.shape[-2:] != (H, W):
            predictions = F.interpolate(
                predictions, size=(H, W), mode='bilinear', align_corners=False
            )
        return predictions

    def _normalize_inputs(
        self,
        support_images: torch.Tensor,
        query_images: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Normalize input images according to configured policy."""
        mode = str(getattr(self, "input_normalization", "zscore")).lower()
        if mode in ("none", "no", "false", "0"):
            return support_images, query_images

        if mode == "scale255":
            def _scale(x: torch.Tensor) -> torch.Tensor:
                x = x.to(dtype=torch.float32)
                mx = x.amax()
                if torch.isfinite(mx) and mx > 1.0:
                    return x / 255.0
                return x
            return _scale(support_images), _scale(query_images)

        if mode == "minmax01":
            def _minmax(x: torch.Tensor) -> torch.Tensor:
                x = x.to(dtype=torch.float32)
                mn = x.amin()
                mx = x.amax()
                if not torch.isfinite(mn) or not torch.isfinite(mx) or (mx - mn) < 1e-8:
                    return torch.zeros_like(x)
                return (x - mn) / (mx - mn)
            return _minmax(support_images), _minmax(query_images)

        # Default: z-score
        def _z(x: torch.Tensor) -> torch.Tensor:
            x = x.to(dtype=torch.float32)
            mean = x.mean()
            std = x.std()
            eps = 1e-6
            if not torch.isfinite(mean) or not torch.isfinite(std) or std < eps:
                return torch.zeros_like(x)
            return (x - mean) / (std + eps)

        return _z(support_images), _z(query_images)
    
    def _handle_3d_input(
        self,
        support_images: torch.Tensor,
        support_labels: torch.Tensor,
        query_images: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Handle 3D volumetric data by extracting 2D slices."""
        
        if support_images.dim() == 6:  # 3D: (B, K, C, H, W, D)
            # Use middle slice
            d = support_images.shape[-1]
            mid_slice = d // 2
            support_images = support_images[..., mid_slice]
            
        # NOTE:
        # Segmentation labels for 2D are commonly shaped (B, K, 1, H, W) which is also 5D.
        # The previous heuristic (dim==5 and last_dim>10) incorrectly treated normal 2D masks
        # as volumetric data and sliced along the W dimension, producing non-square masks.
        #
        # We only slice labels when they are truly volumetric:
        # - (B, K, H, W, D)   : 5D without a channel dim
        # - (B, K, 1, H, W, D): 6D with a channel dim
        if support_labels.dim() == 6:
            # (B, K, 1, H, W, D) (or similar) -> take middle slice in D
            d = support_labels.shape[-1]
            mid_slice = d // 2
            support_labels = support_labels[..., mid_slice]
        elif support_labels.dim() == 5:
            # Either (B, K, 1, H, W) [2D mask w/ channel] or (B, K, H, W, D) [3D volume w/o channel]
            # If the 3rd dim is a channel dim (1), do NOT slice.
            # If the 3rd dim is not 1, treat as (B, K, H, W, D) and slice.
            if support_labels.shape[2] != 1:
                d = support_labels.shape[-1]
                mid_slice = d // 2
                support_labels = support_labels[..., mid_slice]
            
        if query_images.dim() == 5:  # 3D: (B, C, H, W, D)
            d = query_images.shape[-1]
            mid_slice = d // 2
            query_images = query_images[..., mid_slice]
            
        return support_images, support_labels, query_images
    
    def _extract_support_features(self, support_images: torch.Tensor) -> torch.Tensor:
        """Extract features from support images."""
        B, K = support_images.shape[:2]
        
        # Flatten batch and shot dimensions
        support_flat = support_images.flatten(0, 1)  # [B*K, C, H, W]
        # Extract features
        features_flat = self.feature_extractor(support_flat)  # [B*K, feat_dim, h, w]

        # Reshape back
        _, feat_dim, h, w = features_flat.shape
        support_features = features_flat.view(B, K, feat_dim, h, w)
        
        return support_features
    
    def _align_feature_sizes(
        self,
        support_features: torch.Tensor,
        query_features: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Align spatial dimensions between support and query features.
        
        Some backbones (e.g., SAM3/Hiera) may produce slightly different
        output sizes due to internal stride/padding, even for same-sized inputs.
        
        Args:
            support_features: [B, K, C, h1, w1]
            query_features: [B, C, h2, w2]
            
        Returns:
            Aligned support_features and query_features with matching spatial dims
        """
        # Get spatial dimensions
        _, _, _, sh, sw = support_features.shape
        _, _, qh, qw = query_features.shape
        
        # print(f"DEBUG _align_feature_sizes: support {support_features.shape}, query {query_features.shape}")
        
        # If already aligned, return as-is
        if sh == qh and sw == qw:
            # print(f"DEBUG _align_feature_sizes: already aligned")
            return support_features, query_features
        
        # Use the smaller size as target to avoid upsampling artifacts
        target_h = min(sh, qh)
        target_w = min(sw, qw)
        
        # print(f"DEBUG _align_feature_sizes: resizing to ({target_h}, {target_w})")
        
        # Resize support features if needed
        if sh != target_h or sw != target_w:
            B, K, C, _, _ = support_features.shape
            support_flat = support_features.flatten(0, 1)  # [B*K, C, h, w]
            support_flat = F.interpolate(
                support_flat,
                size=(target_h, target_w),
                mode='bilinear',
                align_corners=False
            )
            support_features = support_flat.view(B, K, C, target_h, target_w)
        
        # Resize query features if needed
        if qh != target_h or qw != target_w:
            query_features = F.interpolate(
                query_features,
                size=(target_h, target_w),
                mode='bilinear',
                align_corners=False
            )
        
        return support_features, query_features
    
    def extract_features(self, images: torch.Tensor) -> torch.Tensor:
        """Extract features from images using the backbone."""
        return self.feature_extractor(images)
    
    def get_model_info(self) -> Dict:
        """Get information about the model configuration."""
        return {
            "backbone": self.feature_extractor.get_info(),
            "task_head": self.task_head_module.get_info(),
            "is_train_free": self.is_train_free,
            "total_parameters": sum(p.numel() for p in self.parameters()),
            "trainable_parameters": sum(p.numel() for p in self.parameters() if p.requires_grad)
        }
    
    def freeze_backbone(self):
        """Freeze backbone parameters."""
        self.feature_extractor.freeze()
    
    def unfreeze_backbone(self):
        """Unfreeze backbone parameters."""
        self.feature_extractor.unfreeze()
    
    @classmethod
    def from_config(cls, config: Dict) -> 'MICSTrainFreeSegmentationModel':
        """Create a MICS train-free segmentation model from a config dictionary."""
        return cls(
            backbone_name=config['backbone_name'],
            model_cfg_filename=config.get('model_cfg_filename', 'models.yaml'),
            task_head=config.get('task_head', 'tf_seg'),
            backbone_config=config.get('backbone_config'),
            task_head_config=config.get('task_head_config'),
            device=config.get('device', 'cuda')
        )
    
    @classmethod
    def list_available_backbones(cls) -> List[str]:
        """List all available backbone models."""
        return FeatureExtractorFactory.list_available()
    
    @classmethod
    def list_available_heads(cls) -> Dict[str, List[str]]:
        """List all available task heads."""
        return TaskHeadFactory.list_available()