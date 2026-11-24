"""SAM3 native image and class-text inference."""
from contextlib import nullcontext
from functools import partial, wraps

import torch

from mics.task_heads.sam3_concept_protocol import pil_rgb, run_query


class _CPUPositionCaches(torch.overrides.TorchFunctionMode):
    """Build the vendored position and decoder coordinate caches on CPU."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func in (torch.zeros, torch.arange) and kwargs.get("device") == "cuda":
            kwargs = {**kwargs, "device": "cpu"}
        return func(*args, **kwargs)


class _CPUBoxMemory(torch.overrides.TorchFunctionMode):
    """Skip host-page pinning in upstream CPU-to-CPU box scaling."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.Tensor.pin_memory and args[0].device.type == "cpu":
            return args[0]
        return func(*args, **(kwargs or {}))


def _cpu_box_encoder(encode_boxes):
    @wraps(encode_boxes)
    def encode(*args, **kwargs):
        with _CPUBoxMemory():
            return encode_boxes(*args, **kwargs)
    return encode


def resolve_class_text(dataset, task):
    return {
        ("psma_fdg_lesion_fdg", "tumor"): "total tumor burden",
        ("psma_fdg_lesion_psma", "tumor"): "total tumor burden",
        ("fives", "vessel"): "retinal vessels",
        ("duke_DME_fluid_1", "fluid"): "retinal fluid",
        ("duke_DME_fluid_2", "fluid"): "retinal fluid",
        ("retouch", "multiple_fluids"): "retinal fluid",
        ("word", "head_of_femur_l"): "left femoral head",
        ("word", "head_of_femur_r"): "right femoral head",
        ("flare_organ", "ivc"): "inferior vena cava",
        ("flare_organ", "lag"): "left adrenal gland",
        ("flare_organ", "rag"): "right adrenal gland",
    }.get((dataset, task), task.replace("_", " "))


class Sam3ConceptText(torch.nn.Module):
    method = "sam3_concept_text"

    def __init__(self, checkpoint, device="cuda", confidence_threshold=0.5):
        super().__init__()
        from sam3 import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor

        cpu = torch.device(device).type == "cpu"
        with _CPUPositionCaches() if cpu else nullcontext():
            self.model = build_sam3_image_model(
                checkpoint_path=str(checkpoint), device="cpu", load_from_HF=False,
                enable_inst_interactivity=False,
            ).to(device).eval()
        if cpu:
            encoder = self.model.geometry_encoder
            encoder._encode_boxes = _cpu_box_encoder(encoder._encode_boxes)
        self.processor = Sam3Processor(self.model, device=device, confidence_threshold=confidence_threshold)
        self.checkpoint = str(checkpoint)
        self.processor_source = Sam3Processor.__init__.__code__.co_filename

    @torch.inference_mode()
    def predict(self, query_image, class_text):
        cuda = torch.device(self.processor.device).type == "cuda"
        with torch.autocast("cuda", dtype=torch.bfloat16) if cuda else nullcontext():
            state = self.processor.set_image(pil_rgb(query_image))
            state = self.processor.set_text_prompt(prompt=class_text, state=state)
        masks = state["masks"]
        return masks[:, 0].any(dim=0).byte().cpu().numpy(), {
            "method": self.method, "class_text": class_text,
            "num_instances": len(masks), "confidence_threshold": self.processor.confidence_threshold,
            "checkpoint": self.checkpoint, "processor_source": self.processor_source,
        }


def run_episode(model, ep, paths, transform, device, debug_cfg, metric_names, input_channel_metadata,
                *, evaluation_slices=None, reference_transform=None):
    predict = partial(model.predict, class_text=resolve_class_text(ep.dataset, ep.task))
    return run_query(predict, getattr(model, "method", Sam3ConceptText.method), ep, paths, transform, device, debug_cfg,
                     metric_names, input_channel_metadata, evaluation_slices=evaluation_slices,
                     reference_transform=reference_transform)
