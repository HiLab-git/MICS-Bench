# mics/feature_extractors/config.py
"""
Configuration loader with local checkpoint path support.
"""

import yaml
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, Optional, Any, List, Union
import copy



@dataclass
class ModelConfig:
    """Configuration for a single model."""
    # Required
    model_id: str
    feature_dim: int
    patch_size: int
    image_size: int
    
    # Path configuration
    path_config: Dict[str, Any] = field(default_factory=dict)
    
    # Local checkpoint path (kept for backward compatibility, derived from path_config)
    local_path: Optional[str] = None
    checkpoint_format: str = "auto"  # auto, safetensors, pytorch
    use_local_first: bool = True
    
    # Token handling
    has_cls_token: bool = True
    num_register_tokens: int = 0
    has_distillation_token: bool = False
    
    # Architecture
    vision_model_attr: Optional[str] = None
    loader: str = "transformers"
    model_class: Optional[str] = None
    processor_class: Optional[str] = None
    layer: Optional[int] = None
    
    # Loading options
    torch_dtype: str = "float16"
    trust_remote_code: bool = False
    
    # For Perception Encoder
    config_name: Optional[str] = None
    
    # Metadata
    category: str = "vfm"
    family: str = "vit"
    note: Optional[str] = None
    supported_for_icl: bool = True
    
    # VisualBERT specific
    visual_embedding_dim: Optional[int] = None
    num_regions: Optional[int] = None
    
    # SAM-based models (custom loader)
    checkpoint_type: str = "full"  # "full" or "encoder_only"
    arch: Optional[str] = None  # e.g., "vit_b", "vit_encoder_b"


class ModelRegistry:
    """Model registry with local checkpoint support."""
    
    _instance = None
    _configs: Dict[str, ModelConfig] = {}
    _aliases: Dict[str, str] = {}
    _defaults: Dict[str, Any] = {}
    _loaded: bool = False
    _current_filename: str = "models.yaml"
    _MODEL_FILE_PATTERNS = (
        "model.safetensors",
        "pytorch_model.bin",
        "open_clip_pytorch_model.bin",
        "model.pt",
        "model.pth",
        "*.safetensors",
        "*.bin",
        "*.pt",
        "*.pth",
    )
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    @classmethod
    def _get_config_path(cls, model_cfg_filename: str) -> Path:
        """Get config file path."""
        path = Path(model_cfg_filename)
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[1] / "configs" / path
        return path

    @classmethod
    def _load_configs(cls, model_cfg_filename: str = "models.yaml", force_reload: bool = False):
        """Load configurations from YAML."""
        # 修正：如果文件没变且已加载，且不是强制重载，才跳过
        if cls._loaded and cls._current_filename == model_cfg_filename and not force_reload:
            return
        
        config_path = cls._get_config_path(model_cfg_filename)
        cls._current_filename = model_cfg_filename
        
        with open(config_path, 'r', encoding='utf-8') as f:
            raw = yaml.safe_load(f)
        
        # Extract special sections
        cls._defaults = raw.pop('defaults', {})
        cls._aliases = raw.pop('aliases', {})
        
        # Valid fields for ModelConfig
        import dataclasses
        valid_fields = {f.name for f in dataclasses.fields(ModelConfig)}
        
        # Parse model configs
        cls._configs = {}
        for name, cfg in raw.items():
            if cfg is None:
                continue
            
            # 1. Merge main config with defaults
            merged = copy.deepcopy(cls._defaults)
            # Remove nested path from defaults for top-level merge to avoid overwriting
            default_path = merged.pop('path', {})
            merged.update(cfg)
            
            # 2. Merge path config
            model_path = cfg.get('path', {})
            merged_path = copy.deepcopy(default_path)
            merged_path.update(model_path)
            
            # 3. Populate fields from path config
            merged['path_config'] = merged_path
            if 'local_path' in merged_path:
                merged['local_path'] = merged_path['local_path']
            if 'checkpoint_format' in merged_path:
                merged['checkpoint_format'] = merged_path['checkpoint_format']
            
            # Filter valid fields
            filtered = {k: v for k, v in merged.items() if k in valid_fields}
            
            try:
                cls._configs[name] = ModelConfig(**filtered)
            except Exception as e:
                print(f"Warning: Failed to load {name}: {e}")
        
        cls._loaded = True
        print(f"Loaded {len(cls._configs)} model configurations from {model_cfg_filename}")
    
    @classmethod
    def get_checkpoint_base(cls, model_cfg_filename: str = "models.yaml") -> Path:
        """Get base checkpoint directory."""
        config = Path(__file__).resolve().parents[2] / "configs" / "models.yaml"
        root = Path(yaml.safe_load(config.read_text(encoding="utf-8"))["root"]).expanduser()
        return (config.parent / root).resolve()

    @classmethod
    def get_declared_checkpoint_path(cls, model_name: str, model_cfg_filename: str = "models.yaml") -> Optional[Path]:
        try:
            entry = cls.get(model_name, model_cfg_filename)
        except ValueError:
            return None
        if not entry.local_path:
            return None
        relative = Path(entry.local_path)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Expected a subdirectory of the checkpoint root: {relative}")
        return cls.get_checkpoint_base(model_cfg_filename) / relative

    @classmethod
    def get_local_checkpoint_path(cls, model_name: str, model_cfg_filename: str = "models.yaml") -> Optional[Path]:
        """
        Get full local checkpoint path for a model.
        """
        path = cls.get_declared_checkpoint_path(model_name, model_cfg_filename)
        return path if path is not None and path.exists() else None

    @classmethod
    def _has_model_file(cls, checkpoint_dir: Path) -> bool:
        for pattern in cls._MODEL_FILE_PATTERNS:
            if "*" in pattern:
                if any(path.is_file() for path in checkpoint_dir.glob(pattern)):
                    return True
            elif (checkpoint_dir / pattern).is_file():
                return True
        return False

    @classmethod
    def _is_readme_only(cls, checkpoint_dir: Path) -> bool:
        try:
            entries = [path.name.lower() for path in checkpoint_dir.iterdir()]
        except OSError:
            return False
        return bool(entries) and all(name.startswith("readme") for name in entries)

    @classmethod
    def validate_local_checkpoint(cls, model_name: str, model_cfg_filename: str = "models.yaml") -> Optional[Path]:
        """Validate a declared local checkpoint and fail before any network fallback."""
        config = cls.get(model_name, model_cfg_filename)
        checkpoint_dir = cls.get_declared_checkpoint_path(model_name, model_cfg_filename)
        if checkpoint_dir is None:
            return None

        missing: list[str] = []
        if not checkpoint_dir.exists():
            missing.append("checkpoint directory")
        elif not checkpoint_dir.is_dir():
            missing.append("checkpoint directory (path is not a directory)")
        elif cls._is_readme_only(checkpoint_dir):
            missing.append("real checkpoint files (directory only contains README)")
        else:
            path_config = config.path_config
            if config.loader == "open_clip":
                for filename in ("open_clip_config.json", "open_clip_pytorch_model.bin"):
                    if not (checkpoint_dir / filename).is_file():
                        missing.append(filename)
            elif config.loader in ("custom", "customize"):
                checkpoint_file = path_config.get("checkpoint_file")
                if checkpoint_file and not (checkpoint_dir / checkpoint_file).is_file():
                    missing.append(checkpoint_file)
            else:
                if not (checkpoint_dir / "config.json").is_file():
                    missing.append("config.json")
                if not cls._has_model_file(checkpoint_dir):
                    missing.append("model weight file")

        if missing:
            missing_text = ", ".join(missing)
            raise FileNotFoundError(
                f"Local checkpoint for '{model_name}' is incomplete at {checkpoint_dir}. "
                f"Missing: {missing_text}. HuggingFace fallback is disabled because local_path is declared."
            )

        return checkpoint_dir
    
    @classmethod
    def find_checkpoint_files(cls, model_name: str, model_cfg_filename: str = "models.yaml") -> Dict[str, Optional[Path]]:
        """
        Find checkpoint files for a model.
        """
        # 修正：传入 filename
        checkpoint_dir = cls.get_local_checkpoint_path(model_name, model_cfg_filename)
        
        result = {'model': None, 'config': None, 'processor': None}
        
        if not checkpoint_dir or not checkpoint_dir.exists():
            return result
        
        config = cls.get(model_name, model_cfg_filename)
        fmt = config.path_config.get('checkpoint_format', 'auto')
        
        # Find model file
        if fmt == "safetensors":
            patterns = ["model.safetensors", "*.safetensors"]
        elif fmt == "pytorch" or fmt == "pt":
            patterns = ["pytorch_model.bin", "model.pt", "*.pt", "*.pth"]
        else:  # auto
            patterns = [
                "model.safetensors", "*.safetensors",
                "pytorch_model.bin", "model.pt", "*.pt", "*.pth"
            ]
        
        for pattern in patterns:
            if "*" in pattern:
                matches = list(checkpoint_dir.glob(pattern))
                if matches:
                    result['model'] = matches[0]
                    break
            else:
                fp = checkpoint_dir / pattern
                if fp.exists():
                    result['model'] = fp
                    break
        
        # Find config file
        for name in ["config.json", "model_config.json"]:
            fp = checkpoint_dir / name
            if fp.exists():
                result['config'] = fp
                break
        
        # Find processor config
        for name in ["preprocessor_config.json", "processor_config.json", "tokenizer_config.json"]:
            fp = checkpoint_dir / name
            if fp.exists():
                result['processor'] = fp
                break
        
        return result
    
    @classmethod
    def get(cls, model_name: str, model_cfg_filename: str = "models.yaml") -> ModelConfig:
        """Get model configuration by name or alias."""
        cls._load_configs(model_cfg_filename)
        
        normalized = model_name.lower().replace("-", "_").replace(" ", "_")
        
        # Check alias
        if normalized in cls._aliases:
            normalized = cls._aliases[normalized]
        
        # Direct lookup
        if normalized in cls._configs:
            return cls._configs[normalized]
        
        # Fuzzy match
        for name in cls._configs:
            if normalized in name or name in normalized:
                return cls._configs[name]
        
        available = sorted(cls._configs.keys())[:15]
        raise ValueError(f"Unknown model: {model_name}. Available: {available}...")
    
    @classmethod
    def list_models(cls, model_cfg_filename: str = "models.yaml", category: Optional[str] = None, family: Optional[str] = None) -> List[str]:
        """List models with optional filtering."""
        cls._load_configs(model_cfg_filename)
        
        models = []
        for name, cfg in cls._configs.items():
            if category and cfg.category != category:
                continue
            if family and cfg.family != family:
                continue
            models.append(name)
        
        return sorted(models)
    
    @classmethod
    def list_available_local(cls, model_cfg_filename: str = "models.yaml") -> List[str]:
        """List models with local checkpoints available."""
        cls._load_configs(model_cfg_filename)
        
        available = []
        for name in cls._configs:
            # 修正：内部调用也要传递 filename
            path = cls.get_local_checkpoint_path(name, model_cfg_filename)
            if path and path.exists():
                available.append(name)
        
        return sorted(available)
    
    @classmethod
    def list_families(cls, model_cfg_filename: str = "models.yaml") -> List[str]:
        """List all model families."""
        cls._load_configs(model_cfg_filename)
        return sorted(set(cfg.family for cfg in cls._configs.values()))
    
    @classmethod
    def list_categories(cls, model_cfg_filename: str = "models.yaml") -> Dict[str, List[str]]:
        """List models by category."""
        cls._load_configs(model_cfg_filename)
        
        cats = {"vfm": [], "vl": [], "mllm": []}
        for name, cfg in cls._configs.items():
            if cfg.category in cats:
                cats[cfg.category].append(name)
        
        return {k: sorted(v) for k, v in cats.items()}
    
    @classmethod
    def get_aliases(cls, model_cfg_filename: str = "models.yaml") -> Dict[str, str]:
        """Get all aliases."""
        cls._load_configs(model_cfg_filename)
        return cls._aliases.copy()
    
    @classmethod
    def register(cls, model_name: str, config: Union[ModelConfig, Dict], model_cfg_filename: str = "models.yaml"):
        """Register a new model."""
        cls._load_configs(model_cfg_filename)
        
        if isinstance(config, dict):
            import dataclasses
            valid = {f.name for f in dataclasses.fields(ModelConfig)}
            merged = {**cls._defaults, **config}
            filtered = {k: v for k, v in merged.items() if k in valid}
            config = ModelConfig(**filtered)
        
        cls._configs[model_name.lower()] = config
    
    @classmethod
    def reload(cls, model_cfg_filename: str = "models.yaml"):
        """Force reload."""
        cls._loaded = False
        cls._load_configs(model_cfg_filename=model_cfg_filename, force_reload=True)


# Convenience functions
def get_model_config(model_name: str, model_cfg_filename: str = "models.yaml") -> ModelConfig:
    return ModelRegistry.get(model_name, model_cfg_filename)

def get_checkpoint_path(model_name: str, model_cfg_filename: str = "models.yaml") -> Optional[Path]:
    return ModelRegistry.get_local_checkpoint_path(model_name, model_cfg_filename)

def validate_local_checkpoint(model_name: str, model_cfg_filename: str = "models.yaml") -> Optional[Path]:
    return ModelRegistry.validate_local_checkpoint(model_name, model_cfg_filename)

def list_available_models(model_cfg_filename: str = "models.yaml") -> List[str]:
    return ModelRegistry.list_models(model_cfg_filename)

def list_local_models(model_cfg_filename: str = "models.yaml") -> List[str]:
    return ModelRegistry.list_available_local(model_cfg_filename)
