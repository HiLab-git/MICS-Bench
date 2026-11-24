# Prepare benchmark data

## Configuration layout

```text
configs/
├── paths.example.yaml           # Default data root
├── 00_raw_schema/               # Raw image and mask paths, case ID rules
├── 01schemas/                   # Label mapping, output format, manifest paths
├── 02protocols/
│   ├── datasets/                # Segmentation tasks and support/query selection
│   ├── experiments/             # Models, tasks, shot counts, and seeds
│   └── runtime_transforms/      # Inference preprocessing
└── 03splits/                    # Patient splits by dataset and seed
```

## Preparation steps

Run these steps from the repository root after [installation](../README.md#installation).

0. **Run the notebook demo (optional).** The [tutorial notebook](../usage/mics_tutorial.ipynb) reads the TIFFs in [usage/demo_data](../usage/demo_data/README.md) directly. Start at step 1 to prepare data for the benchmark.

1. **Set the data root and obtain the raw datasets.** The default is `data/` at the repository root. To use a different location, copy [configs/paths.example.yaml](../configs/paths.example.yaml) to `configs/paths.yaml` and set `data_root`. The [one-shot experiment](../configs/02protocols/experiments/prototype_1shot.yaml) lists 63 task protocols that reference 27 dataset schemas. Obtain the images and masks from their respective providers and place them at the paths given in [configs/00_raw_schema](../configs/00_raw_schema), or edit those paths to point to your copies.

2. **Build the canonical data and manifests.** Run `mics.tools.build_canonical` once per dataset schema. This Bash command reads the schema list from the one-shot experiment and runs the converter for each unique schema:

   ```bash
   python - <<'PY'
   import subprocess
   import sys
   from pathlib import Path

   import yaml

   experiment = yaml.safe_load(Path("configs/02protocols/experiments/prototype_1shot.yaml").read_text(encoding="utf-8"))
   schemas = set()
   for entry in experiment["datasets"]:
       protocol = yaml.safe_load(Path(entry["config"]).read_text(encoding="utf-8"))
       schemas.add(protocol["schema"])
   for schema in sorted(schemas):
       subprocess.run([sys.executable, "-m", "mics.tools.build_canonical", "--schema", schema], check=True)
   PY
   ```

   The converter writes the images and masks under `canonical/` and a JSONL manifest per dataset under `canonical/manifests/`, relative to the data root.

3. **Use the patient splits for the experiment seed.** The benchmark loads `configs/03splits/<dataset>/seed_<seed>.json` where available. If a matching file is absent, it samples eligible patients from the manifest using the experiment seed. For a new cohort with a fixed patient split, use `python -m mics.tools.build_splits` and set the matching seed in your experiment config.

4. **Run the benchmark.** Follow the [experiment guide](reproduce.md) to launch the evaluation. The runner builds support/query episodes from the manifests and task protocols.
