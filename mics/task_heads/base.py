# MICS task head base classes.
import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from typing import Dict, Optional, Tuple, Union


class BaseTaskHead(nn.Module, ABC):
    """
    Base class for all ICL task heads.
    
    Task heads process features from support and query sets
    to produce predictions for the query samples.
    """
    
    def __init__(
        self,
        feature_dim: int,
        task_type: str,
        is_train_free: bool = True,
        device: str = "cuda"
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.task_type = task_type
        self.is_train_free = is_train_free
        self.device = device
    
    @abstractmethod
    def forward(
        self,
        support_features: torch.Tensor,
        support_labels: torch.Tensor,
        query_features: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass for ICL prediction.
        
        Args:
            support_features: Support set features [B, K, C, H, W] or [B, K, N, C]
            support_labels: Support set labels [B, K, ...] (format depends on task)
            query_features: Query features [B, C, H, W] or [B, N, C]
            
        Returns:
            predictions: Predictions for query samples
        """
        pass
    
    def get_info(self) -> Dict:
        """Get task head information."""
        return {
            "task_type": self.task_type,
            "feature_dim": self.feature_dim,
            "is_train_free": self.is_train_free,
            "num_parameters": sum(p.numel() for p in self.parameters()),
            "trainable_parameters": sum(p.numel() for p in self.parameters() if p.requires_grad)
        }