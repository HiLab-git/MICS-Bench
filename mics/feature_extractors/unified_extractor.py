# MICS unified feature extractor.
"""
Unified feature extractor with local checkpoint support.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple, List, Union, Any
from pathlib import Path
from PIL import Image
import numpy as np
import json
import os
import torchvision
from .base import BaseFeatureExtractor
from .config import ModelRegistry, ModelConfig, get_model_config, get_checkpoint_path, validate_local_checkpoint

class UnifiedFeatureExtractor(BaseFeatureExtractor):
    """
    Unified feature extractor for all vision models.
    
    Supports loading from:
    1. Local checkpoint (safetensors/pytorch)
    2. HuggingFace Hub (fallback)
    3. Custom loading logic
    
    Usage:
        # Auto-detect local checkpoint
        extractor = UnifiedFeatureExtractor("dinov3_base")
        
        # Force remote loading
        extractor = UnifiedFeatureExtractor("dinov3_base", use_local=False)
        
        # List available models
        print(UnifiedFeatureExtractor.list_available())
        
        # List models with local checkpoints
        print(UnifiedFeatureExtractor.list_local())
    """
    
    def __init__(
        self,
        model_name: str,
        model_cfg_filename: str,
        device: str = "cuda",
        freeze_backbone: bool = True,
        use_local: bool = True,
        # Overrides
        model_id: Optional[str] = None,
        feature_dim: Optional[int] = None,
        patch_size: Optional[int] = None,
        image_size: Optional[int] = None,
        torch_dtype: Optional[str] = None,
        **kwargs
    ):
        """
        Initialize the feature extractor.
        
        Args:
            model_name: Model name or alias
            device: Device to run on
            freeze_backbone: Whether to freeze backbone
            use_local: Whether to use local checkpoint if available
            model_id: Override HuggingFace model ID
            feature_dim: Override feature dimension
            patch_size: Override patch size
            image_size: Override image size
            torch_dtype: Override dtype
        """
        # Get config
        self.config = get_model_config(model_name, model_cfg_filename)
        self.model_cfg_filename = model_cfg_filename
        self.use_local = use_local
        
        # Apply overrides
        if model_id:
            self.config.model_id = model_id
        if feature_dim:
            self.config.feature_dim = feature_dim
        if patch_size:
            self.config.patch_size = patch_size
        if image_size:
            self.config.image_size = image_size
        if torch_dtype:
            self.config.torch_dtype = torch_dtype
        
        # Initialize base class
        super().__init__(
            model_name=model_name,
            pretrained=True,
            device=device,
            freeze_backbone=freeze_backbone
        )
        
        # Set properties
        self._feature_dim = self.config.feature_dim
        self._patch_size = self.config.patch_size
        self._input_size = (self.config.image_size, self.config.image_size)
        
        # Check ICL support
        if not self.config.supported_for_icl:
            print(f"⚠️  Warning: {model_name} may not be suitable for ICL.")
            if self.config.note:
                print(f"   Reason: {self.config.note}")
        
        # Load model
        self._load_model()
        
        if freeze_backbone:
            self.freeze()
    
    def _get_torch_dtype(self) -> torch.dtype:
        """Convert dtype string to torch.dtype."""
        dtype_map = {
            "float16": torch.float16,
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
        }
        return dtype_map.get(self.config.torch_dtype, torch.float16)
    
    def _load_model(self):
        """Load model based on configuration."""
        loader = self.config.loader
        
        # Check for local checkpoint
        local_path = None
        if self.use_local:
            local_path = validate_local_checkpoint(self.model_name, self.model_cfg_filename)
        
        if loader == "transformers":
            self._load_transformers(local_path)
        elif loader == "open_clip":
            self._load_open_clip(local_path)
        elif loader == "custom" or loader == "customize":
            self._load_custom(local_path)
        else:
            raise ValueError(f"Unknown loader: {loader}")
        
        # Log loading info
        source = "local" if local_path and local_path.exists() else "HuggingFace"
        print(f"✓ Loaded {self.model_name} from {source}")
        print(f"  Feature dim: {self._feature_dim}, Patch size: {self._patch_size}")
        print(f"  Image size: {self._input_size}, Family: {self.config.family}")
    
    def _load_transformers(self, local_path: Optional[Path]):
        """Load model using HuggingFace transformers."""
        from transformers import AutoModel, AutoProcessor, AutoImageProcessor
        
        dtype = self._get_torch_dtype()

        print(f"{local_path=}")
        model_source = str(local_path) if local_path and local_path.exists() else self.config.model_id
        
        print(f"{model_source=}")

        print(f"Loading from: {model_source} via Transformers")
        
        # ============ SAM3 特殊处理 ============
        if self.config.family == "sam3":
            self._load_sam3_model(model_source, dtype)
            return

        # Load processor
        try:
            if self.config.processor_class:
                import transformers
                if hasattr(transformers, self.config.processor_class):
                    proc_cls = getattr(transformers, self.config.processor_class)
                    self.processor = proc_cls.from_pretrained(
                        model_source,
                        trust_remote_code=self.config.trust_remote_code
                    )
                else:
                    self.processor = AutoProcessor.from_pretrained(
                        model_source,
                        trust_remote_code=self.config.trust_remote_code
                    )
            else:
                try:
                    self.processor = AutoProcessor.from_pretrained(
                        model_source,
                        trust_remote_code=self.config.trust_remote_code
                    )
                except:
                    self.processor = AutoImageProcessor.from_pretrained(
                        model_source,
                        trust_remote_code=self.config.trust_remote_code
                    )
        except Exception as e:
            print(f"Warning: Could not load processor: {e}")
            self.processor = None
        
        # Load model
        # Don't specify use_safetensors to allow auto-detection of available format
        base_kwargs = {
            "torch_dtype": dtype,
            "trust_remote_code": self.config.trust_remote_code,
        }
        
        # Check if this model needs special handling for large language models
        model_class_name = self.config.model_class or ""
        is_vision_only = "Vision" in model_class_name  # e.g., Blip2VisionModel, BlipVisionModel
        
        # Only large MLLMs need device_map="auto" (requires accelerate)
        needs_device_map = (
            self.config.family in ["llava", "internvl", "qwen2_vl", "qwen3_vl"] 
            and not is_vision_only
        )
        
        # BLIP/BLIP2 need ignore_mismatched_sizes but NOT device_map
        needs_ignore_mismatch = (
            self.config.family in ["blip", "blip2"]
            and not is_vision_only
        )
        
        def load_model(model_cls_or_auto, source, kwargs):
            """Load model with appropriate settings for the model type"""
            if needs_device_map:
                # For large MLLMs: use device_map="auto" and ignore_mismatched_sizes
                kwargs_with_map = {**kwargs, "ignore_mismatched_sizes": True, "device_map": "auto"}
                model = model_cls_or_auto.from_pretrained(source, **kwargs_with_map)
                return model
            elif needs_ignore_mismatch:
                # For BLIP/BLIP2: ignore_mismatched_sizes but load normally
                kwargs_with_mismatch = {**kwargs, "ignore_mismatched_sizes": True}
                try:
                    model = model_cls_or_auto.from_pretrained(source, **kwargs_with_mismatch)
                except Exception as e:
                    if "safetensors" in str(e).lower() or "no file named" in str(e).lower():
                        model = model_cls_or_auto.from_pretrained(source, use_safetensors=False, **kwargs_with_mismatch)
                    else:
                        raise e
                return model.to(self.device)
            else:
                # For vision-only models: try default first, fallback to pytorch_model.bin
                try:
                    model = model_cls_or_auto.from_pretrained(source, **kwargs)
                except Exception as e:
                    if "safetensors" in str(e).lower() or "no file named" in str(e).lower():
                        # Fallback to pytorch_model.bin
                        model = model_cls_or_auto.from_pretrained(source, use_safetensors=False, **kwargs)
                    else:
                        raise e
                return model.to(self.device)
        
        if self.config.model_class:
            import transformers
            if hasattr(transformers, self.config.model_class):
                model_cls = getattr(transformers, self.config.model_class)
                self.model = load_model(model_cls, model_source, base_kwargs)
            else:
                self.model = load_model(AutoModel, model_source, base_kwargs)
        else:
            self.model = load_model(AutoModel, model_source, base_kwargs)
        
        self.model.eval()
        
        # Extract vision encoder
        self.vision_encoder = self._get_vision_encoder()
        
        # Update feature dim from model
        self._update_feature_dim()
        
        self._from_cache = local_path is not None and local_path.exists()

    def _load_open_clip(self, local_path: Path):
        """Load the exact visual tower without materializing the unused text encoder."""
        from open_clip.model import _build_vision_tower
        from open_clip.transform import PreprocessCfg, image_transform_v2

        config = json.loads((local_path / "open_clip_config.json").read_text(encoding="utf-8"))
        architecture = config["model_cfg"]
        vision = _build_vision_tower(architecture["embed_dim"], architecture["vision_cfg"])
        weights = torch.load(local_path / "open_clip_pytorch_model.bin", map_location="cpu", weights_only=True)
        weights = weights.get("state_dict", weights)
        vision.load_state_dict({key.removeprefix("visual."): value for key, value in weights.items()
                                if key.startswith("visual.")}, strict=True)
        self.model = self.vision_encoder = vision.to(self.device).eval()
        preprocess = {**config.get("preprocess_cfg", {}), "size": self.config.image_size}
        self.processor = image_transform_v2(PreprocessCfg(**preprocess), is_train=False)
        self._update_feature_dim()

    def _load_sam3_model(self, model_source: str, dtype: torch.dtype):
        """
        专门处理 SAM3 模型加载。
        
        使用官方推荐方式：加载完整 Sam3Model 并使用 get_vision_features() 方法。
        
        参考: https://huggingface.co/facebook/sam3
        """
        import transformers
        
        # 首先初始化 processor 为 None
        self.processor = None
        
        print(f"Loading SAM3 model from: {model_source}")
        
        # 检查 transformers 版本是否支持 SAM3
        if not hasattr(transformers, 'Sam3Model'):
            raise ImportError(
                "Sam3Model not found. Please upgrade transformers: "
                "pip install --upgrade transformers>=4.45.0"
            )
        
        # ============ 修复 config.json ============
        config = transformers.Sam3Config.from_pretrained(model_source)
        for component in (config, config.vision_config, config.vision_config.backbone_config):
            if not hasattr(component, "pretrain_image_size"):
                component.pretrain_image_size = 1008
        
        try:
            # 加载完整的 Sam3Model（推荐方式，因为有 get_vision_features 方法）
            self.model = transformers.Sam3Model.from_pretrained(
                model_source, config=config,
                torch_dtype=dtype,
                trust_remote_code=self.config.trust_remote_code
            )
            print(f"✓ Loaded Sam3Model successfully")
            print("加载完整的 Sam3Model（推荐方式，因为有 get_vision_features 方法）")
            # 加载 Sam3Processor
            if hasattr(transformers, 'Sam3Processor'):
                try:
                    self.processor = transformers.Sam3Processor.from_pretrained(
                        model_source,
                        trust_remote_code=self.config.trust_remote_code
                    )
                    print(f"✓ Loaded Sam3Processor successfully")
                except Exception as e:
                    print(f"Warning: Could not load Sam3Processor: {e}")
                    self.processor = None
            
        except Exception as e:
            error_msg = str(e)
            print(f"Failed to load Sam3Model: {error_msg}")
            
            # 回退到 Sam3VisionModel
            print("Falling back to Sam3VisionModel...")
            try:
                self.model = transformers.Sam3VisionModel.from_pretrained(
                    model_source, config=config.vision_config,
                    torch_dtype=dtype,
                    trust_remote_code=self.config.trust_remote_code
                )
                print(f"✓ Loaded Sam3VisionModel as fallback")
                print("回退到 Sam3VisionModel")
            except Exception as e2:
                raise RuntimeError(f"Failed to load SAM3: {e}, fallback also failed: {e2}")
        
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # 对于 SAM3，vision_encoder 就是 model 本身（通过 get_vision_features 调用）
        self.vision_encoder = self.model
        
        # 更新 feature_dim
        self._update_sam3_feature_dim()
        
        self._from_cache = Path(model_source).exists() if isinstance(model_source, str) else False

    def _update_sam3_feature_dim(self):
        """根据 SAM3 模型更新 feature_dim。"""
        if hasattr(self.model, 'config'):
            cfg = self.model.config
            # Sam3Model 的 vision_config 中有 fpn_hidden_size
            if hasattr(cfg, 'vision_config') and hasattr(cfg.vision_config, 'fpn_hidden_size'):
                self._feature_dim = cfg.vision_config.fpn_hidden_size
            elif hasattr(cfg, 'fpn_hidden_size'):
                self._feature_dim = cfg.fpn_hidden_size
            elif hasattr(cfg, 'hidden_size'):
                self._feature_dim = cfg.hidden_size
            else:
                self._feature_dim = 256  # SAM3 默认 FPN 输出维度
        else:
            self._feature_dim = 256
        
        print(f"  SAM3 feature_dim set to: {self._feature_dim}")
    
    def _load_custom(self, local_path: Optional[Path]):
        """Load model using custom loader."""
        if self.config.family == "medsam3":
            from ..task_heads.medsam3_adapter import load_native

            base_dir = ModelRegistry.get_declared_checkpoint_path("sam3", self.model_cfg_filename)
            if base_dir is None:
                raise ValueError("MedSAM3 requires a registered local SAM3 base checkpoint")
            native = load_native(base_dir / "sam3.pt", self.device)
            self.model = native.backbone
            self.model.language_backbone = None  # Prototype inference uses forward_image only.
            self.mics_provenance = native.mics_provenance
            self.processor = None
            return
        try:
            from ..utils import model_loader
            
            # Ensure we can import custom loader logic
            if hasattr(model_loader, "load_custom_model"):
                result = model_loader.load_custom_model(
                    model_name=self.model_name,
                    config=self.config,
                    local_path=local_path,
                    device=self.device
                )
                self.model = result.get("model")
                self.processor = result.get("processor")
                self.vision_encoder = result.get("vision_encoder", self.model)
                self._from_cache = result.get("from_cache", False)
            else:
                 raise ImportError("utils.model_loader does not have load_custom_model")

            # Handle case where model is None (e.g., LVM-Med only has vision_encoder)
            if self.model is not None:
                try:
                    self.model = self.model.to(self.device)  
                    self.model.eval()
                except:
                    pass
            
            # Ensure vision_encoder is on device and in eval mode
            if self.vision_encoder is not None and self.vision_encoder is not self.model:
                self.vision_encoder = self.vision_encoder.to(self.device)
                self.vision_encoder.eval()
            
            # Update feature dim
            self._update_feature_dim()

        except Exception as e:
            raise RuntimeError(f"Failed to load custom model {self.model_name}: {e}")
    
    def _get_vision_encoder(self) -> nn.Module:
        """Extract vision encoder from model."""
        if self.config.vision_model_attr is None:
            return self.model
        
        parts = self.config.vision_model_attr.split(".")
        encoder = self.model
        
        for part in parts:
            if hasattr(encoder, part):
                encoder = getattr(encoder, part)
            else:
                print(f"Warning: Could not find '{part}', using full model")
                return self.model
        
        return encoder
    
    # def _update_feature_dim(self):
    #     """Update feature dimension from actual model."""
    #     if hasattr(self.vision_encoder, 'config'):
    #         cfg = self.vision_encoder.config
    #         if hasattr(cfg, 'hidden_size'):
    #             self._feature_dim = cfg.hidden_size
    #         elif hasattr(cfg, 'embed_dim'):
    #             self._feature_dim = cfg.embed_dim
    def _update_feature_dim(self):
        """
        兼容 OpenCLIP (BiomedCLIP) 与 HuggingFace Transformers 的维度更新逻辑。
        """
        # 1. 优先处理 OpenCLIP/Timm 风格 (BiomedCLIP)
        # OpenCLIP 的 ViT 结构使用 .width 存储 Transformer 的隐藏层维度 (如 768)
        if hasattr(self.vision_encoder, 'width'):
            self._feature_dim = self.vision_encoder.width
            
        # 2. 处理 OpenCLIP 的投影输出维度 (如果是非 ViT 结构)
        elif hasattr(self.vision_encoder, 'output_dim'):
            self._feature_dim = self.vision_encoder.output_dim

        # 3. 处理 HuggingFace Transformers 风格
        elif hasattr(self.vision_encoder, 'config'):
            cfg = self.vision_encoder.config
            # 按照优先级尝试获取 hidden_size 或 embed_dim
            if hasattr(cfg, 'hidden_size'):
                self._feature_dim = cfg.hidden_size
            elif hasattr(cfg, 'embed_dim'):
                self._feature_dim = cfg.embed_dim
            elif hasattr(cfg, 'projection_dim'):
                self._feature_dim = cfg.projection_dim
                
        # 4. 最后保底 (某些特殊模型)
        elif hasattr(self.vision_encoder, 'num_features'):
            self._feature_dim = self.vision_encoder.num_features

        print(f"Feature Dimension synchronized: {self._feature_dim}")
    
    def _calculate_tokens_to_remove(self) -> int:
        """Calculate special tokens to remove."""
        tokens = 0
        if self.config.has_cls_token:
            tokens += 1
        tokens += self.config.num_register_tokens
        if self.config.has_distillation_token:
            tokens += 1
        return tokens

    def _resize_for_fixed_backbone_input(self, images: torch.Tensor) -> torch.Tensor:
        """Resize inputs for backbones whose position embeddings require the registry image_size."""
        fixed_size_families = {"vit", "deit", "dinov1", "clip", "biomedclip", "blip2", "medsam3"}
        if self.config.family not in fixed_size_families:
            return images
        target = int(self.config.image_size or 0)
        if target <= 0 or tuple(images.shape[-2:]) == (target, target):
            return images
        return F.interpolate(images, size=(target, target), mode="bilinear", align_corners=False)
    
    # def _normalize_images(self, images: torch.Tensor) -> torch.Tensor:
    #     """
    #     Normalize images using processor config if available.
    #     Otherwise, assumes images are already in correct range (e.g. 0-1).
    #     """
    #     if self.processor is None:
    #         return images

    #     print(f"def _normalize_images: {type(self.processor)=}")
    #     print(f"def _normalize_images: {self.processor.image_processor.image_mean=}")
    #     print(f"def _normalize_images: {self.processor.image_processor.image_std=}")
 
    #     # Check if we can get mean/std from processor
    #     # Standard HF ImageProcessor
    #     try:
    #         if hasattr(self.processor, "image_mean") and hasattr(self.processor, "image_std"):
    #             mean = torch.tensor(self.processor.image_mean, device=images.device).view(1, -1, 1, 1)
    #             std = torch.tensor(self.processor.image_std, device=images.device).view(1, -1, 1, 1)
    #             # Assume images are 0-1 float
    #             return (images - mean) / std
    #     except:
    #         pass
            
    #     return images
    # def _normalize_images(self, images: torch.Tensor) -> torch.Tensor:
    #         """
    #         使用 processor 及其嵌套的 image_processor 属性进行图像归一化。
    #         """
    #         if self.processor is None:
    #             print(f"⚠️  Warning: not define image processor. Returning original images.")
    #             return images
            
    #         print(f"def _normalize_images: {type(self.processor)=}")

    #         try:
    #             # 1. 优先检查嵌套的 image_processor (针对 SigLIP/MedSigLIP 等组合处理器)
    #             if hasattr(self.processor, "image_processor"):
    #                 img_proc = self.processor.image_processor
    #                 if hasattr(img_proc, "image_mean") and hasattr(img_proc, "image_std"):
    #                     mean = torch.tensor(img_proc.image_mean, device=images.device).view(1, -1, 1, 1)
    #                     std = torch.tensor(img_proc.image_std, device=images.device).view(1, -1, 1, 1)
    #                     return (images.to(mean.dtype) - mean) / std

    #             # 2. 回退到直接检查 processor (针对普通 ImageProcessor)
    #             if hasattr(self.processor, "image_mean") and hasattr(self.processor, "image_std"):
    #                 mean = torch.tensor(self.processor.image_mean, device=images.device).view(1, -1, 1, 1)
    #                 std = torch.tensor(self.processor.image_std, device=images.device).view(1, -1, 1, 1)
    #                 return (images.to(mean.dtype) - mean) / std
                    
    #         except Exception as e:
    #             # 将 pass 改为输出 warning
    #             print(f"⚠️  Warning: Error during normalization: {e}. Returning original images.")
            
    #         print(f"def _normalize_images: after norm [ {images.min()} - {images.max()} ]") 
    #         return images

    def _normalize_images(self, images: torch.Tensor) -> torch.Tensor:
            """
            使用 processor 及其嵌套的 image_processor 属性进行图像归一化。
            """
            if self.processor is None:
                # print(f"⚠️  Warning: not define image processor. Returning original images.")
                return images
            
            # print(f"def _normalize_images: {type(self.processor)=}")

            try:
                # 1. 优先检查嵌套的 image_processor (针对 SigLIP/MedSigLIP 等组合处理器)
                if hasattr(self.processor, "image_processor"):
                    img_proc = self.processor.image_processor
                    
                    # 兼容多种命名：image_mean/image_std (SigLIP) 或 mean/std (DeiT)
                    m = getattr(img_proc, "image_mean", getattr(img_proc, "mean", None))
                    s = getattr(img_proc, "image_std", getattr(img_proc, "std", None))
                    
                    if m is not None and s is not None:
                        mean = torch.tensor(m, device=images.device).view(1, -1, 1, 1)
                        std = torch.tensor(s, device=images.device).view(1, -1, 1, 1)
                        images = (images.to(mean.dtype) - mean) / std
                        # print(f"def _normalize_images: after norm [ {images.min():.4f} - {images.max():.4f} ]")
                        return images

                # 2. 回退到直接检查 processor (针对普通 ImageProcessor，如 DeiT 直接加载)
                # 兼容多种命名：image_mean/image_std 或 mean/std
                m = getattr(self.processor, "image_mean", getattr(self.processor, "mean", None))
                s = getattr(self.processor, "image_std", getattr(self.processor, "std", None))

                if m is not None and s is not None:
                    mean = torch.tensor(m, device=images.device).view(1, -1, 1, 1)
                    std = torch.tensor(s, device=images.device).view(1, -1, 1, 1)
                    images = (images.to(mean.dtype) - mean) / std
                    # print(f"def _normalize_images: after norm [ {images.min():.4f} - {images.max():.4f} ]")
                    return images
                
                # 3. 如果 processor 是 Compose，遍历其中的 Normalize        
                if isinstance(self.processor, torchvision.transforms.Compose):
                    for t in self.processor.transforms:
                        if isinstance(t, torchvision.transforms.Normalize):
                            mean = torch.tensor(t.mean, device=images.device).view(1, -1, 1, 1)
                            std = torch.tensor(t.std, device=images.device).view(1, -1, 1, 1)
                            images = (images.to(mean.dtype) - mean) / std
                            # print(f"def _normalize_images: after norm [ {images.min():.4f} - {images.max():.4f} ]")
                            return images  
            except Exception as e:
                print(f"⚠️  Warning: Error during normalization: {e}. Returning original images.")
            
            # 如果逻辑都没命中，打印警告并返回原图
            # print(f"⚠️  Warning: No mean/std found in processor. Returning original images.")
            return images


    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Extract features from images.
        
        Args:
            images: [B, C, H, W] tensor, float32, 0-1 range.
            
        Returns:
            features: [B, feature_dim, h, w] tensor
        """
        
        # Apply normalization if needed
        images = self._normalize_images(images)
        
        # Cast to model dtype to avoid dtype mismatch (prefer actual params dtype)
        target_for_dtype = self.vision_encoder if getattr(self, "vision_encoder", None) is not None else self.model
        try:
            model_dtype = next(target_for_dtype.parameters()).dtype
        except (StopIteration, AttributeError):
            model_dtype = self._get_torch_dtype()
        if images.dtype != model_dtype:
            images = images.to(dtype=model_dtype)
        
        images = self._resize_for_fixed_backbone_input(images)
        B, C, H, W = images.shape
        
        with torch.set_grad_enabled(not self.freeze_backbone):
            # Debug: print family for troubleshooting
            # print(f"DEBUG: self.config.family = '{self.config.family}', type = {type(self.config.family)}")
            
            # ============ 按模型族分发 ============
            
            # SigLIP / SigLIP2 - 使用 get_image_features
            if self.config.family in ["siglip", "medsiglip", "siglip2"]:
                features = self._forward_siglip(images)
            
            # BLIP - 使用 get_image_features
            elif self.config.family == "blip":
                features = self._forward_blip(images)
            
            # BLIP2 - 使用 get_image_features
            elif self.config.family == "blip2":
                features = self._forward_blip2(images)
            
            # DINOv2 / DINOv3 - 使用 last_hidden_state
            elif self.config.family in ["raddino", "dinov1", "dinov2", "dinov3"]:
            # elif self.config.family in ["dinov2", "dinov3"]:
                features = self._forward_dinov2(images)
            
            # BEiT - 使用 last_hidden_state
            elif self.config.family == "beit":
                features = self._forward_beit(images)
            
            # CLIP - 使用 vision_model
            elif self.config.family == "clip":
                features = self._forward_clip(images)

            # OpenCLIP (BiomedCLIP) - 使用 open_clip 的 vision tower
            elif self.config.family == "biomedclip":
                features = self._forward_open_clip(images)
            
            # Perception Encoder (PerceptionLM)
            elif self.config.family == "perception_encoder" and hasattr(self.model, "get_image_features"):
                outputs = self.model.get_image_features(pixel_values=images)
                features = outputs
                      
            # SAM3 models
            elif self.config.family == "medsam3":
                pyramid = self.model.forward_image(images * 2 - 1)
                layer = self.config.layer
                features = pyramid["vision_features"] if layer is None else pyramid["backbone_fpn"][layer]
            elif self.config.family in ["sam3"]:
                # print(" goto self.config.family in [sam3]: ")
                features = self._forward_sam3(images)
                # print(f"sam3 {features.shape=}")
            
            # SAM-based models (SAM, MedSAM, LVM-Med) - custom loader
            elif self.config.family in ["sam","medsam", "lvmmed"]:
                features = self._forward_sam_custom(images)

            elif self.config.family == "sam2":    
                features = self._forward_sam2_custom(images)

            # 默认处理（ViT, DeiT 等）
            else:
                if self.config.family == "raddino":
                    raise

                target_model = self.vision_encoder if self.vision_encoder is not self.model else self.model
                
                # Try calling with pixel_values first (standard for transformers vision models)
                try:
                    if self.config.loader == "transformers":
                         outputs = target_model(pixel_values=images, output_hidden_states=True)
                    else:
                         outputs = target_model(images, output_hidden_states=True)
                         print("def forward:", outputs.size() ) 
                except TypeError:
                    try:
                        outputs = target_model(images, output_hidden_states=True)
                    except TypeError:
                        outputs = target_model(images)
                
                features = self._extract_features(outputs)
        
        # Reshape to spatial format [B, C, h, w]
        features = self._reshape_to_spatial(features, H, W)
        
        # Cast output back to float32 for downstream compatibility
        if features.dtype != torch.float32:
            features = features.float()
        
        return features
    
    def _forward_siglip(self, images: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for SigLIP / SigLIP2 models.
        
        使用 vision_model 获取 patch tokens。
        
        Reference:
        - https://huggingface.co/google/siglip-base-patch16-224
        - https://huggingface.co/google/siglip2-base-patch16-224
        
        Args:
            images: [B, C, H, W] normalized images
            
        Returns:
            features: [B, N, C] sequence features
        """
        # print(f"Using SigLIP forward (family={self.config.family})")
        
        B, C, H, W = images.shape
        
        # SigLIP 需要特定的输入尺寸，进行 resize
        model_size = self._input_size[0]  # e.g., 384 for siglip_so400m
        if H != model_size or W != model_size:
            print(f"SigLIP: Resizing input from ({H}, {W}) to ({model_size}, {model_size})")
            images = F.interpolate(
                images, 
                size=(model_size, model_size), 
                mode='bilinear', 
                align_corners=False
            )

        # print(f"medsiglip: before norm [ {images.min()} - {images.max()} ]")
        # Google-Health/medsiglip/serving/predictor.py:482-484 ：
        # if self.config.family in ["medsiglip",]:
        #     inputs = self.processor(images=[images], return_tensors="pt").to(self.model.device)
        #     image_embeddings = self.model.get_image_features(**inputs)    
            
        #     print(image_embeddings.shape)
        #     raise
            # self.processor
            # images = images.astype(np.float32) / float(np.iinfo(images.dtype).max)
            # normalize = lambda x: (x.float() - x.float().min()) / (x.float().max() - x.float().min())
            # normalize = lambda x: (x.float() - x.float().mean()) / (x.float().std() + 1e-6)
            # images = normalize(images)

            # preprocess = lambda x: (F.interpolate(x.float(), (448, 448), mode="bilinear", align_corners=False) * 0.00392156862 - 0.5) / 0.5
            # images = preprocess(images)
            

        # print(f"medsiglip: after norm [ {images.min()} - {images.max()} ]")

        # 使用 vision_model 获取完整的 patch tokens
        if hasattr(self.model, 'vision_model'):
            outputs = self.model.vision_model(pixel_values=images, output_hidden_states=True)
        else:
            outputs = self.model(pixel_values=images, output_hidden_states=True)
        
        # 提取 last_hidden_state
        if hasattr(outputs, 'last_hidden_state'):
            features = outputs.last_hidden_state
        elif hasattr(outputs, 'hidden_states') and outputs.hidden_states is not None:
            features = outputs.hidden_states[-1]
        else:
            raise ValueError(f"Cannot extract features from SigLIP output: {type(outputs)}")
        
        # print(f"SigLIP raw features shape: {features.shape}")
        
        # SigLIP 没有 CLS token，所有 token 都是 patch tokens
        # 不需要移除特殊 token
        
        return features
    
    def _forward_blip(self, images: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for BLIP models.
        
        使用 BlipModel.vision_model 获取 ViT 特征。
        注意：必须加载完整 BlipModel 然后提取 vision_model，因为 
        BlipVisionModel 直接加载时权重键名不匹配。
        
        Reference: https://huggingface.co/Salesforce/blip-image-captioning-base
        
        Args:
            images: [B, C, H, W] normalized images
            
        Returns:
            features: [B, N, C] sequence features
        """
        # 使用 vision_encoder（从完整 BlipModel 中提取的 vision_model）
        vision_model = self.vision_encoder if self.vision_encoder is not None else self.model
        outputs = vision_model(pixel_values=images, output_hidden_states=True)
        features = self._extract_features(outputs)
        return features
    
    def _forward_blip2(self, images: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for BLIP2 models.
        
        使用 Blip2Model.vision_model 获取 ViT 特征（不经过 Q-Former）。
        注意：必须加载完整 Blip2Model 然后提取 vision_model，因为 
        Blip2VisionModel 直接加载时权重键名不匹配。
        
        Reference: https://huggingface.co/Salesforce/blip2-opt-2.7b
        
        Args:
            images: [B, C, H, W] normalized images
            
        Returns:
            features: [B, N, C] ViT patch embeddings
        """
        # 使用 vision_encoder（从完整 Blip2Model 中提取的 vision_model）
        vision_model = self.vision_encoder if self.vision_encoder is not None else self.model
        outputs = vision_model(pixel_values=images, output_hidden_states=True)
        features = self._extract_features(outputs)
        return features
    
    # def _forward_dinov2(self, images: torch.Tensor) -> torch.Tensor:
    #     """
    #     Forward pass for DINOv2 / DINOv3 models.
        
    #     使用 outputs.last_hidden_state。
        
    #     Reference: https://huggingface.co/facebook/dinov2-base
        
    #     Args:
    #         images: [B, C, H, W] normalized images
            
    #     Returns:
    #         features: [B, N, C] sequence features (不含 CLS token)
    #     """
    #     print(f"Using DINOv2/v3 forward (family={self.config.family})")
        
    #     outputs = self.model(pixel_values=images, output_hidden_states=True)
        
    #     # DINOv2 返回 last_hidden_state: [B, num_patches + 1, hidden_size]
    #     # 第一个 token 是 CLS token
    #     if hasattr(outputs, 'last_hidden_state'):
    #         features = outputs.last_hidden_state
    #     elif hasattr(outputs, 'hidden_states') and outputs.hidden_states is not None:
    #         features = outputs.hidden_states[-1]
    #     else:
    #         raise ValueError(f"Cannot extract features from DINOv2 output: {type(outputs)}")
        
    #     print(f"DINOv2 raw features shape: {features.shape}")
        
    #     # 移除 CLS token 和 register tokens
    #     tokens_to_remove = self._calculate_tokens_to_remove()
    #     if tokens_to_remove > 0 and features.dim() == 3:
    #         features = features[:, tokens_to_remove:, :]
    #         print(f"DINOv2 after removing {tokens_to_remove} tokens: {features.shape}")
        
    #     return features
    
    def _forward_dinov2(self, images: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for DINOv1, DINOv2, DINOv3 models.
        
        使用 outputs.last_hidden_state: 修改使用前几层特征icl,看是否能验证 “特征空间坍缩 与 平滑” 猜想
        
        Reference: https://huggingface.co/facebook/dinov2-base
        
        Args:
            images: [B, C, H, W] normalized images
            
        Returns:
            features: [B, N, C] sequence features (不含 CLS token)
        """
        # print(f"Using DINOv2/v3 forward (family={self.config.family})")
        # print(f"Using DINOv2/v3 forward (family={self.config.keys()})")
        # print(f"Using DINOv2/v3 forward (layer——num={self.config.layer})")
        # raise
        outputs = self.model(pixel_values=images, output_hidden_states=True)
        # print(f"{self.config.family} keys:  {outputs.keys()=}")


        # 在提取最终 features 之前，插入 SVD 分析
        # raise

        hidden_states = outputs.hidden_states
        '''
            dinov1 keys:  outputs.keys()=odict_keys(['last_hidden_state', 'pooler_output', 'hidden_states'])                                                                                                                                                                                                                
            Total entries in hidden_states: 13                                                                                                                                                                                                                                                                              
            ----------------------------------------                                                                                                                                                                                                                                                                        
            Embedding Layer | Shape: [1, 197, 768]                                                                                                                                                                                                                                                                          
            Layer 1         | Shape: [1, 197, 768]                                                                                                                                                                                                                                                                          
            Layer 2         | Shape: [1, 197, 768]                                                                                                                                                                                                                                                                          
            Layer 3         | Shape: [1, 197, 768]                                                                                                                                                                                                                                                                          
            Layer 4         | Shape: [1, 197, 768]                                                                                                                                                                                                                                                                          
            Layer 5         | Shape: [1, 197, 768]                                                                                                                                                                                                                                                                          
            Layer 6         | Shape: [1, 197, 768]                                                                                                                                                                                                                                                                          
            Layer 7         | Shape: [1, 197, 768]                                                                                                                                                                                                                                                                          
            Layer 8         | Shape: [1, 197, 768]                                                                                                                                                                                                                                                                          
            Layer 9         | Shape: [1, 197, 768]                                                                                                                                                                                                                                                                          
            Layer 10        | Shape: [1, 197, 768]                                                                                                                                                                                                                                                                          
            Layer 11        | Shape: [1, 197, 768]                                                                                                                                                                                                                                                                          
            Layer 12        | Shape: [1, 197, 768]                                                     

            dinov2 keys:  outputs.keys()=odict_keys(['last_hidden_state', 'pooler_output', 'hidden_states'])                                                                                                                                                                                                                
            Total entries in hidden_states: 13                                                                                                                                                                                                                                                                              
            ----------------------------------------                                                                                                                                                                                                                                                                        
            Embedding Layer | Shape: [1, 1370, 768]                                                                                                                                                                                                                                                                         
            Layer 1         | Shape: [1, 1370, 768]                                                                                                                                                                                                                                                                         
            Layer 2         | Shape: [1, 1370, 768]                                                                                                                                                                                                                                                                         
            Layer 3         | Shape: [1, 1370, 768]                                                                                                                                                                                                                                                                         
            Layer 4         | Shape: [1, 1370, 768]                                                                                                                                                                                                                                                                         
            Layer 5         | Shape: [1, 1370, 768]                                                                                                                                                                                                                                                                         
            Layer 6         | Shape: [1, 1370, 768]                                                                                                                                                                                                                                                                         
            Layer 7         | Shape: [1, 1370, 768]
            Layer 8         | Shape: [1, 1370, 768]
            Layer 9         | Shape: [1, 1370, 768]
            Layer 10        | Shape: [1, 1370, 768]
            Layer 11        | Shape: [1, 1370, 768]
            Layer 12        | Shape: [1, 1370, 768]


            dinov3 keys:  outputs.keys()=odict_keys(['last_hidden_state', 'pooler_output', 'hidden_states'])                                                                                                                                                                                                                
            Total entries in hidden_states: 13                                                                                                                                                                                                                                                                              
            ----------------------------------------                                                                                                                                                                                                                                                                        
            Embedding Layer | Shape: [1, 201, 768]                                                                                                                                                                                                                                                                          
            Layer 1         | Shape: [1, 201, 768]                                                                                                                                                                                                                                                                          
            Layer 2         | Shape: [1, 201, 768]                                                                                                                                                                                                                                                                          
            Layer 3         | Shape: [1, 201, 768]                                                                                                                                                                                                                                                                          
            Layer 4         | Shape: [1, 201, 768]                                                                                                                                                                                                                                                                          
            Layer 5         | Shape: [1, 201, 768]                                                                                                                                                                                                                                                                          
            Layer 6         | Shape: [1, 201, 768]                                                                                                                                                                                                                                                                          
            Layer 7         | Shape: [1, 201, 768]                                                                                                                                                                                                                                                                          
            Layer 8         | Shape: [1, 201, 768]
            Layer 9         | Shape: [1, 201, 768]
            Layer 10        | Shape: [1, 201, 768]
            Layer 11        | Shape: [1, 201, 768]
            Layer 12        | Shape: [1, 201, 768]
        '''






        # layer_idx=5
        # features = outputs.hidden_states[layer_idx]
        # # # features = outputs.last_hidden_state
        # # # 假设 features 是原始输出 [1, 201, 768]

        # Save debug figures under MICS_ANALYSIS_DIR when needed.







        # print(f"Total entries in hidden_states: {len(hidden_states)}")
        # print("-" * 40)

        # for i, layer_feat in enumerate(hidden_states):
        #     if i == 0:
        #         layer_name = "Embedding Layer"
        #     else:
        #         layer_name = f"Layer {i}"
            
        #     print(f"{layer_name:15} | Shape: {list(layer_feat.shape)}")
        # raise

        # DINOv2 返回 last_hidden_state: [B, num_patches + 1, hidden_size]
        # 第一个 token 是 CLS token
        if self.config.layer in range(13):
            features = outputs.hidden_states[self.config.layer]
            # print( f"{self.config.layer=}")
            # raise "{self.config.layer=}"
        elif hasattr(outputs, 'last_hidden_state'):
            features = outputs.last_hidden_state
            # raise "last_hidden_state"
        elif hasattr(outputs, 'hidden_states') and outputs.hidden_states is not None:
            features = outputs.hidden_states[-1]
        else:
            raise ValueError(f"Cannot extract features from DINOv2 output: {type(outputs)}")
        
        # print(f"{self.config.family} raw features shape: {features.shape}")
        
        # 移除 CLS token 和 register tokens
        tokens_to_remove = self._calculate_tokens_to_remove()
        if tokens_to_remove > 0 and features.dim() == 3:
            features = features[:, tokens_to_remove:, :]
            # print(f"{self.config.family} after removing {tokens_to_remove} tokens: {features.shape}")
        
        return features
    
    def _forward_beit(self, images: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for BEiT models.
        
        使用 outputs.last_hidden_state。
        
        Reference: https://huggingface.co/microsoft/beit-base-patch16-224-pt22k
        
        Args:
            images: [B, C, H, W] normalized images
            
        Returns:
            features: [B, N, C] sequence features (不含 CLS token)
        """
        # print(f"Using BEiT forward")
        
        outputs = self.model(pixel_values=images, output_hidden_states=True)
        
        # BEiT 返回 last_hidden_state: [B, num_patches + 1, hidden_size]
        # 第一个 token 是 CLS token
        if hasattr(outputs, 'last_hidden_state'):
            features = outputs.last_hidden_state
        elif hasattr(outputs, 'hidden_states') and outputs.hidden_states is not None:
            features = outputs.hidden_states[-1]
        else:
            raise ValueError(f"Cannot extract features from BEiT output: {type(outputs)}")
        
        print(f"BEiT raw features shape: {features.shape}")
        
        # 移除 CLS token
        tokens_to_remove = self._calculate_tokens_to_remove()
        if tokens_to_remove > 0 and features.dim() == 3:
            features = features[:, tokens_to_remove:, :]
            print(f"BEiT after removing {tokens_to_remove} tokens: {features.shape}")
        
        return features
    
    def _forward_clip(self, images: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for CLIP models.
        
        使用 vision_model 获取 patch tokens。
        
        Reference: https://huggingface.co/openai/clip-vit-large-patch14
        
        Args:
            images: [B, C, H, W] normalized images
            
        Returns:
            features: [B, N, C] sequence features (不含 CLS token)
        """
        # print(f"Using CLIP forward")
        
        # 使用 vision_model 获取完整的 patch tokens
        if hasattr(self.model, 'vision_model'):
            outputs = self.model.vision_model(pixel_values=images, output_hidden_states=True)
        elif hasattr(self.model, 'get_image_features'):
            # get_image_features 返回 [B, hidden_size] 的 pooled 特征
            # 对于 ICL 我们需要 patch tokens，这不是理想选择
            features = self.model.get_image_features(pixel_values=images)
            if features.dim() == 2:
                features = features.unsqueeze(1)  # [B, 1, hidden_size]
            print(f"CLIP pooled features shape: {features.shape}")
            return features
        else:
            outputs = self.model(pixel_values=images, output_hidden_states=True)
        
        # 提取 last_hidden_state
        if hasattr(outputs, 'last_hidden_state'):
            features = outputs.last_hidden_state
        elif hasattr(outputs, 'hidden_states') and outputs.hidden_states is not None:
            features = outputs.hidden_states[-1]
        else:
            raise ValueError(f"Cannot extract features from CLIP output: {type(outputs)}")
        
        # print(f"CLIP raw features shape: {features.shape}")
        
        # 移除 CLS token
        tokens_to_remove = self._calculate_tokens_to_remove()
        if tokens_to_remove > 0 and features.dim() == 3:
            features = features[:, tokens_to_remove:, :]
            # print(f"CLIP after removing {tokens_to_remove} tokens: {features.shape}")
        
        return features

    def _forward_open_clip(self, images: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for OpenCLIP-based models (e.g., BiomedCLIP).
        
        For timm-based vision towers, use forward_intermediates to get spatial tokens,
        then apply the OpenCLIP head projection to match embed_dim.
        """
        # print("Using OpenCLIP forward (family=biomedclip)")
        
        target_model = self.vision_encoder if self.vision_encoder is not None else self.model
        
        # Prefer spatial intermediates for patch tokens
        if hasattr(target_model, "forward_intermediates"):
            try:
                outputs = target_model.forward_intermediates(
                    images,
                    indices=6,
                    intermediates_only=True,
                    output_fmt="NCHW",
                )

                # print(outputs.keys())
                # raise
                if isinstance(outputs, dict) and outputs.get("image_intermediates"):
                    features = outputs["image_intermediates"][-1]
                    features = self._apply_open_clip_head_projection(features, target_model)
                    return features
            except TypeError:
                pass
        
        # Fallback: regular forward (may be pooled features)
        outputs = target_model(images)
        if isinstance(outputs, tuple) and len(outputs) == 2:
            _, tokens = outputs
            return tokens
        
        return self._extract_features(outputs)

    def _apply_open_clip_head_projection(
        self, features: torch.Tensor, target_model: nn.Module
    ) -> torch.Tensor:
        """
        Apply OpenCLIP head projection on spatial features if possible.
        
        Expects features in [B, C, H, W] and projects channel dim to embed_dim.
        """
        head = getattr(target_model, "head", None)
        if head is None or not isinstance(features, torch.Tensor) or features.dim() != 4:
            return features
        
        # Skip if head contains attention pooling (expects pooled inputs)
        for module in head.modules():
            name = module.__class__.__name__.lower()
            if "attentionpool" in name:
                return features
        
        B, C, H, W = features.shape
        feat_flat = features.permute(0, 2, 3, 1).reshape(B * H * W, C)
        proj = head(feat_flat)
        proj = proj.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        return proj
    

    def _forward_sam_custom(self, images: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for SAM-based models (SAM, MedSAM, LVM-Med).
        
        These models are loaded via custom loader and expect:
        - Input: [B, 3, 1024, 1024] tensor
        - Output: [B, 256, 64, 64] tensor
        
        Args:
            images: [B, C, H, W] normalized images
            
        Returns:
            features: [B, 256, 64, 64] spatial features
        """
        B, C, H, W = images.shape
        
        # SAM models expect 1024x1024 input
        model_size = self.config.image_size  # Should be 1024
        
        if H != model_size or W != model_size:
            images_resized = F.interpolate(
                images,
                size=(model_size, model_size),
                mode='bilinear',
                align_corners=False
            )
        else:
            images_resized = images
        
        # if elif self.config.family in ["sam","medsam", "lvmmed"]:
        if self.config.family in ["sam",]:
            # SAM models expect pixel values in [0, 255] range, then normalized
            # If input is in [0, 1] range, scale to [0, 255]
            if images_resized.max() <= 1.0:
                images_resized = images_resized * 255.0
            
            # Apply SAM's normalization (ImageNet stats)
            pixel_mean = torch.tensor([123.675, 116.28, 103.53], device=images_resized.device).view(1, 3, 1, 1)
            pixel_std = torch.tensor([58.395, 57.12, 57.375], device=images_resized.device).view(1, 3, 1, 1)
            images_normalized = (images_resized - pixel_mean) / pixel_std
        
        elif self.config.family in ["medsam"]:
            # images_normalized = (images_resized - images_resized.min()) / (images_resized.max() - images_resized.min())
            normalize = lambda x: (x.float() - x.float().min()) / (x.float().max() - x.float().min())
            images_normalized = normalize(images_resized)
        
        elif self.config.family in ["lvmmed"]:
            # images_normalized = ((images_normalized - images_normalized.min()) * (1/(images_normalized.max() - images_normalized.min()) * 255)).astype('uint8')
            normalize = lambda x: (x.float() - x.float().min()) / (x.float().max() - x.float().min())
            images_normalized = normalize(images_resized)* 255

        # Use vision_encoder directly (SAM encoder expects tensor input, not kwargs), no fpn layers
        # vision_outputs = self.model.image_encoder(images_normalized)
        features = self.vision_encoder(images_normalized)
        # print(f"{self.config.family} type:  {type(features)=}")
        # print(f"{self.config.family} size:  {features.size()=}")
        
        # Output should already be [B, 256, 64, 64] for SAM-based models
        return features

    def _forward_sam2_custom(self, images: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for SAM-based models (SAM, MedSAM, LVM-Med).
        
        These models are loaded via custom loader and expect:
        - Input: [B, 3, 1024, 1024] tensor
        - Output: [B, 256, 64, 64] tensor
        
        Args:
            images: [B, C, H, W] normalized images
            
        Returns:
            features: [B, 256, 32, 32] spatial features
        """
        B, C, H, W = images.shape
        
        # SAM models expect 1024x1024x3 input numpy arr
        model_size = self.config.image_size  # Should be 1024
        
        if H != model_size or W != model_size:
            images_resized = F.interpolate(
                images,
                size=(model_size, model_size),
                mode='bilinear',
                align_corners=False
            )
        else:
            images_resized = images

        # image_t = images_resized[0]
        # tensor → numpy → HWC 
        # image_np = image_t.detach().cpu().numpy().transpose(1, 2, 0).astype(np.float32)


        # if image_np.max() <= 1.0: 
        #     image_np = (image_np * 255).clip(0, 255).astype("uint8")
        

        if self.config.layer in range(3): # fpn layer: 0, 1 , 2
            # dict_keys(['vision_features', 'vision_pos_enc', 'backbone_fpn'])
            features = self.model.model.image_encoder(images_resized.float())['backbone_fpn'][self.config.layer]
        else:
            # # Use vision_encoder directly (SAM encoder expects tensor input, not kwargs)
            # self.model.set_image(image_np)
            # features = self.model.get_image_embedding()
            features = self.model.model.image_encoder(images_resized.float())['vision_features']

        # image_tensor = image_t.unsqueeze(0).float()
        # vision_outputs = self.model.model.image_encoder(image_tensor)
        # fpn = vision_outputs["backbone_fpn"]
        # if isinstance(fpn, (tuple, list)):
        #     print("backbone_fpn is tuple/list, length =", len(fpn))
        #     for i, x in enumerate(fpn):
        #         print(f"  level_{i}: type={type(x)}, shape={tuple(x.shape)}")
        # backbone_fpn is tuple/list, length = 3                                                                                                                                                                                 
        # level_0: type=<class 'torch.Tensor'>, shape=(1, 256, 256, 256)                                                                                                                                                       
        # level_1: type=<class 'torch.Tensor'>, shape=(1, 256, 128, 128)                                                                                                                                                       
        # level_2: type=<class 'torch.Tensor'>, shape=(1, 256, 64, 64)   



        # print("_forward_sam2_custom: ", vision_outputs.keys())
        # print("_forward_sam2_custom: ", vision_outputs.size())

        # Output should already be [B, 256, 32, 32] for SAM2-based models
        return features

    def _forward_sam3(self, images: torch.Tensor) -> torch.Tensor:  
        """  
        Forward pass for SAM3 models.
        
        使用官方推荐的 get_vision_features() 方法获取视觉特征。
        
        参考: https://huggingface.co/facebook/sam3
        
        SAM3 uses:
        - image_size: 1008 (not 1024!)
        - patch_size: 14
        - 1008 / 14 = 72, feature map is 72x72
        
        Args:  
            images: [B, C, H, W] normalized images  
            
        Returns:  
            features: [B, C, h, w] spatial features  
        """  
        B, C, H, W = images.shape  
        
        # SAM3 使用 1008x1008 输入
        model_size = 1008
        
        if H != model_size or W != model_size:  
            images_resized = F.interpolate(
                images, 
                size=(model_size, model_size), 
                mode='bilinear', 
                align_corners=False
            )  
        else:  
            images_resized = images  
        
        # print(f"SAM3 input shape: {images_resized.shape}")

        # 使用官方推荐的 get_vision_features 方法
        if hasattr(self.model, 'get_vision_features'):
            # get_vision_features sam3 keys:  outputs.keys()=odict_keys(['last_hidden_state', 'fpn_hidden_states', 'fpn_position_encoding'])
            outputs = self.model.get_vision_features(pixel_values=images_resized)
            # print(f"get_vision_features {self.config.family} keys:  {outputs.keys()=}")
            
            if self.config.layer in range(4): # fpn layer: 0, 1 , 2, 3
                # print("layer num:",self.config.layer)                                                                    
                features = outputs["fpn_hidden_states"][self.config.layer]
            else:
                # print("layer num: last_hidden_state")
                features = outputs.last_hidden_state      

        # print(f"SAM3 raw features shape: {features.shape}")  
        # 如果是 [B, seq_len, C] 格式，reshape 成 [B, C, H, W]
        if features.dim() == 3:
            B_out, seq_len, C_out = features.shape
            # SAM3: 1008/14 = 72, 所以 seq_len 应该是 72*72 = 5184
            h = w = int(seq_len ** 0.5)
            if h * w != seq_len:
                # 尝试找到最佳因数分解
                for i in range(int(seq_len ** 0.5), 0, -1):
                    if seq_len % i == 0:
                        h = i
                        w = seq_len // i
                        break
            features = features.permute(0, 2, 1).reshape(B_out, C_out, h, w)
            # print(f"SAM3 reshaped features: {features.shape}")
        elif features.dim() == 4:
            # 已经是 [B, C, H, W] 格式
            # print(f"SAM3 features already spatial: {features.shape}")
            pass
        
        return features

    def _extract_features(self, outputs: Any) -> torch.Tensor:
        """Extract features from model outputs."""
        
        # Priority 1: last_hidden_state (most common for ViT-based models)
        if hasattr(outputs, 'last_hidden_state'):
            hidden = outputs.last_hidden_state
        # Priority 2: vision_hidden_states (for SAM3 and similar multi-scale models)
        elif hasattr(outputs, 'vision_hidden_states') and outputs.vision_hidden_states is not None:
            # Take the last layer's hidden state
            hidden = outputs.vision_hidden_states[-1]
        # Priority 3: image_embeddings (for SAM2 and older SAM models)
        elif hasattr(outputs, 'image_embeddings') and outputs.image_embeddings is not None:
            hidden = outputs.image_embeddings
        # Priority 4: hidden_states tuple
        elif hasattr(outputs, 'hidden_states') and outputs.hidden_states is not None:
            # Some models return hidden_states as tuple, take the last one
            hidden = outputs.hidden_states[-1]
        # Priority 5: Direct tensor or tuple
        elif isinstance(outputs, tuple):
            hidden = outputs[0]
        elif isinstance(outputs, torch.Tensor):
            hidden = outputs
        # Priority 6: Dict-like outputs
        elif isinstance(outputs, dict):
            if 'last_hidden_state' in outputs:
                hidden = outputs['last_hidden_state']
            elif 'vision_hidden_states' in outputs:
                hidden = outputs['vision_hidden_states'][-1]
            elif 'image_embeddings' in outputs:
                hidden = outputs['image_embeddings']
            else:
                raise ValueError(f"Cannot extract features from dict with keys: {outputs.keys()}")
        else:
            raise ValueError(f"Cannot extract features from {type(outputs)}")
        
        # print("def _extract_features before remove:", hidden.size())

        # Remove special tokens
        tokens_to_remove = self._calculate_tokens_to_remove()
        
        if tokens_to_remove > 0 and hidden.dim() == 3:
            if self.config.has_distillation_token:
                hidden = hidden[:, 1:-1, :]
            else:
                hidden = hidden[:, tokens_to_remove:, :]
        
        # print("def _extract_features:", hidden.size())
        return hidden
    
    def _reshape_to_spatial(self, features: torch.Tensor, orig_H: int, orig_W: int) -> torch.Tensor:
        """Reshape [B, N, C] or [B, C, N] or 4D formats to [B, C, h, w]."""
        
        # Handle 4D [B, C, H, W] or [B, H, W, C]
        if features.dim() == 4:
            if features.shape[1] == self._feature_dim:
                # Already [B, C, H, W]
                return features
            elif features.shape[3] == self._feature_dim:
                # [B, H, W, C] -> [B, C, H, W]
                return features.permute(0, 3, 1, 2)
            return features

        # Handle 2D [B*N, C] or [total_tokens, C]
        if features.dim() == 2:
            # Try to unpack based on batch size (if we had access to it, but here we don't directly)
            # However, _reshape_to_spatial is usually called on 3D. 
            # If 2D reached here, it's likely [N, C] for a single image.
            features = features.unsqueeze(0)

        B, dim1, dim2 = features.shape
        
        # Identify Channels (C) and Tokens (N) based on feature_dim
        if dim2 == self._feature_dim:
            # Format is [B, N, C]
            N, C = dim1, dim2
            features_nc = features
        elif dim1 == self._feature_dim:
            # Format is [B, C, N]
            C, N = dim1, dim2
            features_nc = features.transpose(1, 2)
        else:
            # Fallback
            N, C = dim1, dim2
            features_nc = features

        h = orig_H // self._patch_size
        w = orig_W // self._patch_size
        
        if N != h * w:
            hw = int(N ** 0.5)
            if hw * hw == N:
                h = w = hw
            else:
                for i in range(int(N**0.5), 0, -1):
                    if N % i == 0:
                        h = i
                        w = N // i
                        break
        
        return features_nc.transpose(1, 2).reshape(B, C, h, w)
    
    def extract_patch_tokens(self, images: torch.Tensor) -> torch.Tensor:
        """Extract patch tokens [B, N, C]."""
        # Apply normalization if needed
        images = self._normalize_images(images)
        
        # Cast to model dtype
        model_dtype = self._get_torch_dtype()
        if images.dtype != model_dtype:
            images = images.to(dtype=model_dtype)
        
        with torch.set_grad_enabled(not self.freeze_backbone):
            target_model = self.vision_encoder if self.vision_encoder is not self.model else self.model
            
            # Try calling with pixel_values first (standard for transformers)
            try:
                if self.config.loader == "transformers":
                    outputs = target_model(pixel_values=images, output_hidden_states=True)
                else:
                    outputs = target_model(images, output_hidden_states=True)
            except TypeError:
                try:
                    outputs = target_model(images, output_hidden_states=True)
                except TypeError:
                    outputs = target_model(images)
        
        features = self._extract_features(outputs)
        
        # Cast output back to float32 for downstream compatibility
        if features.dtype != torch.float32:
            features = features.float()
        
        return features
    
    def get_cls_token(self, images: torch.Tensor) -> torch.Tensor:
        """Get CLS token or mean pooling."""
        if not self.config.has_cls_token:
            tokens = self.extract_patch_tokens(images)
            return tokens.mean(dim=1)
        
        # Apply normalization if needed
        images = self._normalize_images(images)
        
        # Cast to model dtype
        model_dtype = self._get_torch_dtype()
        if images.dtype != model_dtype:
            images = images.to(dtype=model_dtype)
        
        with torch.set_grad_enabled(not self.freeze_backbone):
            target_model = self.vision_encoder if self.vision_encoder is not self.model else self.model
            
            try:
                if self.config.loader == "transformers":
                    outputs = target_model(pixel_values=images, output_hidden_states=True)
                else:
                    outputs = target_model(images, output_hidden_states=True)
            except TypeError:
                try:
                    outputs = target_model(images, output_hidden_states=True)
                except TypeError:
                    outputs = target_model(images)
        
        if hasattr(outputs, 'last_hidden_state'):
            cls_token = outputs.last_hidden_state[:, 0, :]
        elif isinstance(outputs, tuple):
            cls_token = outputs[0][:, 0, :]
        else:
            cls_token = outputs[:, 0, :]
        
        # Cast output back to float32 for downstream compatibility
        if cls_token.dtype != torch.float32:
            cls_token = cls_token.float()
        
        return cls_token
    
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
    def list_categories(cls) -> Dict[str, List[str]]:
        """List by category."""
        return ModelRegistry.list_categories()
    
    @classmethod
    def get_model_info(cls, model_name: str, model_cfg_filename: str) -> Dict[str, Any]:
        """Get model info."""
        config = get_model_config(model_name, model_cfg_filename)
        local_path = get_checkpoint_path(model_name, model_cfg_filename)
        
        return {
            "model_id": config.model_id,
            "feature_dim": config.feature_dim,
            "patch_size": config.patch_size,
            "image_size": config.image_size,
            "has_cls_token": config.has_cls_token,
            "num_register_tokens": config.num_register_tokens,
            "category": config.category,
            "family": config.family,
            "loader": config.loader,
            "supported_for_icl": config.supported_for_icl,
            "has_local_checkpoint": local_path is not None and local_path.exists(),
            "local_path": str(local_path) if local_path else None,
        }
