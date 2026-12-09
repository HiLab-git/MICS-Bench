# MICS-Bench: A Benchmark of Foundation Models for Medical In-Context Segmentation

[![arXiv](https://img.shields.io/badge/arXiv-2612.13165-b31b1b.svg)](https://arxiv.org/abs/2612.13165)

<div align="center">
  <p>
    <strong>Huamin Wang</strong><sup>1,2</sup>,
    <strong>Rongzhao Zhang</strong><sup>2</sup>,
    <strong>Jie Xu</strong><sup>2</sup>,
    <strong>Hanyu Jiang</strong><sup>3</sup>,
    <strong>Wenjun Liao</strong><sup>4</sup>,
    <strong>Shichuan Zhang</strong><sup>4</sup>,
    <strong>Shaoting Zhang</strong><sup>1,2</sup>,
    <strong>Guotai Wang</strong><sup>1,2,*</sup>
  </p>
  <p>
    <sup>1</sup> School of Mechanical and Electrical Engineering, University of Electronic Science and Technology of China, Chengdu, China<br>
    <sup>2</sup> Shanghai Artificial Intelligence Laboratory, Shanghai, China<br>
    <sup>3</sup> Department of Radiology, Functional and Molecular Imaging Key Laboratory of Sichuan Province, West China Hospital, Sichuan University, Chengdu, China<br>
    <sup>4</sup> Department of Radiation Oncology, Sichuan Cancer Center, Radiation Oncology Key Laboratory of Sichuan Province, Sichuan Clinical Research Center for Cancer, Sichuan Cancer Hospital and Institute, University of Electronic Science and Technology of China, Chengdu, China
  </p>
  <p><sup>*</sup> Corresponding author</p>
</div>

- MICS-Bench provides a unified framework for training-free evaluation of foundation models for medical in-context segmentation, covering 19 models across 9 medical imaging modalities.
- `UnifiedFeatureExtractor` provides a unified interface for extracting visual features from 19 off-the-shelf foundation models, including models from the DINO, SAM, BLIP, CLIP, and SigLIP families.

## News

- 2026.12.9:  MICS-Bench is now available on [arXiv](https://arxiv.org/abs/2612.13165).
- 2026.11.27: Release MICS-Bench official code.

## Overview

<div align="center">
  Figure 1. Overview of the MICS benchmark. (a) Number of subjects across segmentation targets. (b) Normalized intensity distributions across nine medical imaging modalities. (c) ROI ratio distributions of segmentation targets across the MICS benchmark. (d) Unified foundation-model-based in-context segmentation pipeline. (e) Cross-modality comparison of representative foundation-model backbones.<br>
  <img src="./figures/main_figure.png" alt="MICS-Bench framework and evaluation overview" width="90%">
</div>

<div align="center">
  Figure 2. Overview of in-context segmentation performance in terms of Dice for foundation models under the 1-shot setting, averaged over tasks within each medical modality.<br>
  <img src="./figures/overview_performance.png" alt="Dice score heatmap by model and imaging modality" width="90%">
</div>

## Installation

From the repository root, create a Conda environment and install [requirements.txt](requirements.txt). A CUDA GPU is recommended for inference.

```bash
conda create -n mics-bench python=3.11 -y
conda activate mics-bench
python -m pip install -r requirements.txt
python -m ipykernel install --user --name mics-bench --display-name "MICS-Bench"
```

## Get Started

### Outline

```text
MICS-Bench/
├── README.md
├── LICENSE
├── requirements.txt
├── run_mics.py
├── configs/
│   ├── models.yaml             # Checkpoint root
│   ├── paths.example.yaml
│   ├── 00_raw_schema/
│   ├── 01schemas/
│   ├── 02protocols/
│   │   ├── datasets/
│   │   ├── experiments/
│   │   └── runtime_transforms/
│   └── 03splits/
├── mics/
│   ├── configs/models.yaml     # Model registry
│   ├── core/
│   ├── data/
│   ├── evaluation/
│   ├── feature_extractors/
│   │   ├── unified_extractor.py      # Unified visual feature extraction interface
│   │   ├── universal_icl_model.py    # Combines encoders with segmentation heads
│   │   └── source/                   # Upstream SAM, SAM2 implementations
│   ├── inference/                    # Experiment orchestration, prediction output, and TTA
│   ├── task_heads/
│   ├── tools/
│   ├── transforms/
│   └── utils/
├── scripts/benchmark/
│   ├── run_benchmark.py               # Benchmark CLI with experiment overrides
│   └── predict_text.py
├── docs/
│   ├── data.md                        # Benchmark data preparation
│   └── reproduce.md                   # Commands to reproduce experiments
├── figures/
└── usage/
    ├── mics_tutorial.ipynb
    └── demo_data/
```

### Download model weights

1. Set `root` in [configs/models.yaml](configs/models.yaml) to your checkpoint directory. The default `../checkpoints` resolves to `checkpoints/` at the repository root. You can also use an absolute path.
2. Download each model from the source listed in the [model registry](mics/configs/models.yaml). Place its files under `root` using the registry's `path.local_path` and, where specified, `checkpoint_file`. Keep the configuration, processor files, and weight shards together for Hugging Face models.

The demo uses [MedSAM](https://github.com/bowang-lab/MedSAM) and [SAM3](https://huggingface.co/facebook/sam3):

```text
checkpoints/
├── medsamv1/
│   └── medsam_vit_b.pth
└── sam3/
    └── ...  # Hugging Face model and processor files
```

Access to the SAM3 files requires approval on Hugging Face.

### Jupyter Tutorial

Open [usage/mics_tutorial.ipynb](usage/mics_tutorial.ipynb) in VS Code or Jupyter, select the **MICS-Bench** kernel, and run all cells. The single lung field example loads a support and query pair, extracts features with the unified image encoder, builds support prototypes, and predicts the query mask. The notebook saves the foreground similarity maps and mask overlays in `usage/demo_data/`. To try another encoder, change the `models` list. See the [data guide](docs/data.md) for the demo inputs.

### Run the benchmark

Prepare the datasets as described in the [data guide](docs/data.md), then run the one-shot prototype benchmark:

```bash
python run_mics.py --experiment configs/02protocols/experiments/prototype_1shot.yaml
```

See the [experiment guide](docs/reproduce.md) for smaller runs and evaluation settings.

MICS-Bench includes adapters for native SAM3 and MedSAM3 text segmentation. Both use the SAM3 base checkpoint at `<root>/sam3/sam3.pt`.

- **SAM3** (`sam3_concept_text`). Install the [official SAM3 Python package](https://github.com/facebookresearch/sam3/tree/2d1cbaeac7b52ca64baf61e58973d0940ae843d0) in the environment used to run this experiment.
- **MedSAM3** (`medsam3_concept_text`). The adapter uses the source bundled in [mics/task_heads/MedSAM3](mics/task_heads/MedSAM3). Download the [MedSAM3 LoRA weights](https://github.com/Joey-S-Liu/MedSAM3) to `<root>/medsam3/v1/best_lora_weights.pt`.

Run the two native adapters in separate Python processes because both import a package named `sam3`. The tutorial and prototype benchmark use the SAM3 image encoder from Transformers with the Hugging Face model files listed above.

## Acknowledgment and Statement

We thank the dataset creators and model developers whose work makes this benchmark possible. MICS-Bench code is released under the [Apache License 2.0](LICENSE). Upstream code, model weights, and datasets follow their respective terms.

### Models and software

We thank the teams behind the 18 models evaluated in the prototype benchmark and the MedSAM3 team for their additional text segmentation backend.

| Model | Upstream repository |
| --- | --- |
| ViT | [google-research/vision_transformer](https://github.com/google-research/vision_transformer) |
| DeiT | [facebookresearch/deit](https://github.com/facebookresearch/deit) |
| DINO | [facebookresearch/dino](https://github.com/facebookresearch/dino) |
| DINOv2 | [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) |
| DINOv3 | [facebookresearch/dinov3](https://github.com/facebookresearch/dinov3) |
| RAD-DINO | [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) · [RAD-DINO-MAIRA-2 model card](https://huggingface.co/microsoft/rad-dino-maira-2) |
| CLIP | [openai/CLIP](https://github.com/openai/CLIP) |
| BiomedCLIP | [mlfoundations/open_clip](https://github.com/mlfoundations/open_clip) · [Microsoft BiomedCLIP model card](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224) |
| SigLIP | [google-research/big_vision](https://github.com/google-research/big_vision) |
| SigLIP2 | [google-research/big_vision](https://github.com/google-research/big_vision) |
| MedSigLIP | [Google-Health/medsiglip](https://github.com/Google-Health/medsiglip) |
| BLIP | [salesforce/BLIP](https://github.com/salesforce/BLIP) |
| BLIP-2 | [salesforce/LAVIS](https://github.com/salesforce/LAVIS) |
| SAM | [facebookresearch/segment-anything](https://github.com/facebookresearch/segment-anything) |
| MedSAM | [bowang-lab/MedSAM](https://github.com/bowang-lab/MedSAM) |
| SAM 2.1 | [facebookresearch/sam2](https://github.com/facebookresearch/sam2) |
| MedSAM2 | [bowang-lab/MedSAM2](https://github.com/bowang-lab/MedSAM2) |
| SAM 3 | [facebookresearch/sam3](https://github.com/facebookresearch/sam3) |
| MedSAM3 | [Joey-S-Liu/MedSAM3](https://github.com/Joey-S-Liu/MedSAM3) |

We also thank the maintainers of [PyTorch](https://github.com/pytorch/pytorch), [Transformers](https://github.com/huggingface/transformers), [OpenCLIP](https://github.com/mlfoundations/open_clip), and [SciPy](https://github.com/scipy/scipy). 

### Datasets

We thank the teams who collected and annotated the datasets listed in the benchmark paper.

| Modality | Protocol | Dataset | URL |
| --- | --- | --- | --- |
| CT | ceCT | MSD-Pancreas | [Medical Segmentation Decathlon](https://medicaldecathlon.com/) |
| CT | non-ceCT | WORD | [WORD](https://github.com/HiLab-git/WORD) |
| MR | FLAIR, T1Gd, T2 | MSD-Brain | [Medical Segmentation Decathlon](https://medicaldecathlon.com/) |
| MR | T2, ADC | MSD-Prostate | [Medical Segmentation Decathlon](https://medicaldecathlon.com/) |
| MR | Cine | MSD-Cardiac | [Medical Segmentation Decathlon](https://medicaldecathlon.com/) |
| MR | Multi-sequence | FLARE 2022 | [FLARE Task 3](https://huggingface.co/datasets/FLARE-MedFM/FLARE-Task3-DomainAdaption) |
| X-ray | PA | Shenzhen | [Mendeley Data](https://data.mendeley.com/datasets/8gf9vpkhgy/2) |
| X-ray | Panoramic | PandentalMSBench | [Mendeley Data](https://data.mendeley.com/datasets/hxt48yk462/1) |
| Fundus | Fundus photography | REFUGE | [REFUGE](https://refuge.grand-challenge.org/) |
| Fundus | Fundus photography | FIVES | [FIVES](https://www.heywhale.com/mw/dataset/62c2b55b913a54a660384a97) |
| OCT | SD-OCT | Duke DME | [Duke DME](https://people.duke.edu/~sf59/Chiu_BOE_2014_dataset.htm) |
| OCT | SD-OCT | RETOUCH | [RETOUCH](https://www.kaggle.com/datasets/saivikassingamsetty/retouch) |
| Dermoscopy | Dermoscopy | ISIC 2017 | [ISIC 2017](https://www.kaggle.com/datasets/moon1570/isic-2017-train-val-test-images-and-masks) |
| Ultrasound | Echocardiography | CAMUS | [CAMUS](https://www.kaggle.com/datasets/parsakh/camus-echocardiography-image-dataset) |
| PET | FDG PET | PSMA–FDG | [Zenodo](https://zenodo.org/records/15281784) |
| PET | FDG, PSMA PET | FLARE 2025 | [FLARE Task 3](https://huggingface.co/datasets/FLARE-MedFM/FLARE-Task3-DomainAdaption) |
| Endoscopy | Colonoscopy | Kvasir-SEG | [Kvasir-SEG](https://datasets.simula.no/kvasir-seg/) |

## Citation

If you find this code useful, please reference in your paper:

```bibtex
@article{wang2026micsbench,
  author  = {Huamin Wang and Rongzhao Zhang and Jie Xu and Hanyu Jiang and Wenjun Liao and Shichuan Zhang and Shaoting Zhang and Guotai Wang},
  title   = {{MICS-Bench}: A Benchmark of Foundation Models for Medical In-Context Segmentation},
  journal = {arXiv preprint arXiv:2612.13165},
  year    = {2026},
  doi     = {10.48550/arXiv.2612.13165},
  url     = {https://arxiv.org/abs/2612.13165}
}
```
