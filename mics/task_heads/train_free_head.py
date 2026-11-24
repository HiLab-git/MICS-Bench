# MICS training-free task head.
import torch
import torch.nn.functional as F
from typing import Dict, Optional, Tuple, Union

from .base import BaseTaskHead

from .prototype_match import (
    compute_support_prototypes,
    prototype_matching_from_prototypes,
    prototype_matching_segmentation as prototype_head,
)


class TrainFreeSegmentationHead(BaseTaskHead):
    """Train-free support/query segmentation head for MICS."""
    
    def __init__(
        self,
        feature_dim: int,
        refinement_rounds: int = 3,
        threshold: float = 0.7,
        consistency: bool = False,
        multi_shot_aggregation: str = 'mean',
        device: str = "cuda",
        **kwargs
    ):
        super().__init__(
            feature_dim=feature_dim,
            task_type="segmentation",
            is_train_free=True,
            device=device
        )
        
        self.multi_shot_aggregation = multi_shot_aggregation

        self.matching_strategy = kwargs.get("matching_strategy", "prototype")
        self.extra_config = kwargs

    @torch.inference_mode()
    def forward(
        self,
        support_features: torch.Tensor,
        support_labels: torch.Tensor,
        query_features: torch.Tensor,
        support_images: Optional[torch.Tensor] = None,
        return_attention: bool = False,
        target_size: Optional[tuple[int, int]] = None,
        support_prototypes: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict]]:
        """Predict a binary query mask from support/query feature maps.
        
        Args:
            support_features: [B, K, C, h, w] Support features
            support_labels: [B, K, H, W] Support masks
            query_features: [B, C, h, w] Query features
            support_images: Unused; reserved for a stable call signature.
            return_attention: Whether to return internal prediction maps
            
        Returns:
            predictions: [B, 1, H, W] Predicted query masks
        """
        H, W = target_size or support_labels.shape[-2:]
        
        if self.matching_strategy == "prototype":
            if support_prototypes is None:
                # Compute all K support prototypes in one batched operation.
                all_predictions = prototype_head(
                    query_features=query_features,
                    support_features=support_features,
                    support_masks=support_labels,
                    target_size=(H, W),
                )  # [B, K, 1, H, W]
            else:
                all_predictions = prototype_matching_from_prototypes(
                    query_features=query_features,
                    support_prototypes=support_prototypes,
                    target_size=(H, W),
                )
        else:
            raise NotImplementedError("MICS only supports prototype train-free segmentation.")

        # Multi-shot aggregation
        if self.multi_shot_aggregation == 'mean':
            predictions = all_predictions.mean(dim=1)
        elif self.multi_shot_aggregation == 'max':
            predictions = all_predictions.max(dim=1)[0]
        elif self.multi_shot_aggregation == 'weighted':
            weights = all_predictions.mean(dim=(2,3,4), keepdim=True)
            weights = F.softmax(weights, dim=1)
            predictions = (all_predictions * weights).sum(dim=1)
        else:
            predictions = all_predictions.mean(dim=1)

        if return_attention:
            return predictions, {'per_shot_predictions': all_predictions}
        return predictions

    @torch.inference_mode()
    def build_support_prototypes(self, support_features: torch.Tensor, support_labels: torch.Tensor) -> torch.Tensor:
        return compute_support_prototypes(support_features, support_labels)