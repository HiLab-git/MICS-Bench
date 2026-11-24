"""Load the native SAM3 detector and published MedSAM3 v1 adapter offline."""
import importlib
import json
import sys
from pathlib import Path

import torch
import yaml

from mics.task_heads.sam3_concept_text.sam3_concept import Sam3ConceptText, _CPUPositionCaches, _cpu_box_encoder


VENDOR = Path(__file__).resolve().parent / "MedSAM3"


def _import_native():
    if not (VENDOR / "sam3/__init__.py").is_file():
        raise FileNotFoundError(f"Missing MedSAM3 source snapshot: {VENDOR}")
    for name, module in tuple(sys.modules.items()):
        if name == "lora_layers" or name == "sam3" or name.startswith("sam3."):
            origin = getattr(module, "__file__", None)
            if not origin or VENDOR not in Path(origin).resolve().parents:
                raise RuntimeError(f"{name} already loaded from {origin}; start MedSAM3 in a fresh process")
    sys.path.insert(0, str(VENDOR))
    try:
        builder = importlib.import_module("sam3.model_builder")
        lora = importlib.import_module("lora_layers")
        processor = importlib.import_module("sam3.model.sam3_image_processor")
        for module in (builder, lora, processor):
            if VENDOR not in Path(module.__file__).resolve().parents:
                raise ImportError(f"Wrong MedSAM3 import: {module.__file__}")
        return builder, lora, processor
    finally:
        sys.path.remove(str(VENDOR))


def _load_base(model, checkpoint):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    state = state.get("model", state)
    expected = model.state_dict()
    detector = {name: state[f"detector.{name}"] for name in expected if f"detector.{name}" in state}
    model.load_state_dict(detector, strict=True)
    return len(detector)


def _load_lora(model, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    expected = {name for name, _ in model.named_parameters() if name.endswith((".lora_A", ".lora_B"))}
    if not expected or set(state) != expected:
        raise ValueError(f"MedSAM3 LoRA keys: missing={sorted(expected - set(state))[:8]}, "
                         f"unexpected={sorted(set(state) - expected)[:8]}")
    model.load_state_dict(state, strict=False)
    return len(expected)


def load_native(checkpoint, device="cuda"):
    checkpoint = Path(checkpoint).expanduser().absolute()
    from mics.feature_extractors.config import ModelRegistry

    adapter = ModelRegistry.get("medsam3")
    lora_path = ModelRegistry.validate_local_checkpoint("medsam3") / adapter.path_config["checkpoint_file"]
    config = VENDOR / "configs/full_lora_config.yaml"
    bpe = VENDOR / "sam3/assets/bpe_simple_vocab_16e6.txt.gz"
    for path in (checkpoint, lora_path, config, bpe):
        if not path.is_file():
            raise FileNotFoundError(path)
    source = json.loads(Path(__file__).with_name("MedSAM3.UPSTREAM.json").read_text(encoding="utf-8"))
    device = torch.device(device)
    if device.type == "cpu":
        build_context = _CPUPositionCaches()
    elif device.type == "cuda" and torch.cuda.is_available():
        build_context = torch.cuda.device(device if device.index is not None else torch.cuda.current_device())
    else:
        raise ValueError(f"Unsupported or unavailable MedSAM3 device: {device}")
    builder, lora, _ = _import_native()
    with build_context:
        model = builder.build_sam3_image_model(bpe_path=str(bpe), device="cpu", load_from_HF=False)
    base_count = _load_base(model, checkpoint)
    settings = yaml.safe_load(config.read_text(encoding="utf-8"))["lora"]
    model = lora.apply_lora_to_model(model, lora.LoRAConfig(**{**settings, "dropout": 0.0}))
    lora_count = _load_lora(model, lora_path)
    model = model.to(device).eval()
    if device.type == "cpu":
        encoder = model.geometry_encoder
        encoder._encode_boxes = _cpu_box_encoder(encoder._encode_boxes)
    stat = checkpoint.stat()
    lora_stat = lora_path.stat()
    model.mics_provenance = dict(base_checkpoint=str(checkpoint), base_size_bytes=stat.st_size,
                                 base_mtime_ns=stat.st_mtime_ns, upstream_commit=source["commit"], lora_checkpoint=str(lora_path),
                                 lora_size_bytes=lora_stat.st_size, lora_mtime_ns=lora_stat.st_mtime_ns,
                                 lora_config=str(config), bpe_path=str(bpe),
                                 base_tensors=base_count, lora_tensors=lora_count, model_builder_source=builder.__file__)
    return model


class MedSAM3ConceptText(Sam3ConceptText):
    method = "medsam3_concept_text"

    def __init__(self, checkpoint, device, confidence_threshold):
        torch.nn.Module.__init__(self)
        self.model = load_native(checkpoint, device)
        from sam3.model.sam3_image_processor import Sam3Processor

        self.processor = Sam3Processor(self.model, device=device, confidence_threshold=confidence_threshold)
        self.checkpoint = str(checkpoint)
        self.processor_source = Sam3Processor.__init__.__code__.co_filename

    def predict(self, query_image, class_text):
        prediction, metadata = super().predict(query_image, class_text)
        return prediction, {**metadata, **self.model.mics_provenance}


def build_model(method, checkpoint, device="cuda", confidence_threshold=0.5):
    if method != MedSAM3ConceptText.method:
        raise ValueError(f"Unsupported MedSAM3 concept method: {method}")
    return MedSAM3ConceptText(checkpoint, device, confidence_threshold)
