"""Run one native text adapter in an isolated Python process on a Shenzhen query."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mics.feature_extractors.config import ModelRegistry
from mics.transforms.runtime import RuntimeTransform
from mics.task_heads.sam3_concept_text.sam3_concept import Sam3ConceptText


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("method", choices=["sam3_concept_text", "medsam3_concept_text"])
    cli.add_argument("query", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--device", default="cuda")
    args = cli.parse_args()
    checkpoint = ModelRegistry.get_declared_checkpoint_path("sam3") / "sam3.pt"
    transform = RuntimeTransform({"normalization": "modality_preprocess",
                                 "intensity_spec": {"mode": "clip", "range": [0, 255]},
                                 "letterbox": {"enabled": True, "target": 1008, "pad_value": "min"}})
    image, state = transform.image(np.load(args.query))
    if args.method == "medsam3_concept_text":
        from mics.task_heads.medsam3_adapter import MedSAM3ConceptText
        cls = MedSAM3ConceptText
    else:
        cls = Sam3ConceptText
    with torch.inference_mode():
        model = cls(checkpoint, args.device, 0.5)
        mask, _ = model.predict(image, "lung")
    np.save(args.output, transform.inverse_mask(mask, state))


if __name__ == "__main__":
    main()
