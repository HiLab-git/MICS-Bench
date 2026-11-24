# Reproduce the benchmark

Run the commands from the repository root in Bash after [preparing the data](data.md) and [configuring the model weights](../README.md#get-started).

## 1-shot

```bash
# Transform: runtime_baseline.yaml, ...
# Experiment: prototype_1shot.yaml
# Equivalent: python run_mics.py --experiment configs/02protocols/experiments/prototype_1shot.yaml
# run_benchmark.py experiment overrides: --shots, --models, --tasks, --seeds, --support-pool-size, --query-num, --folds.
# Paths: --experiment, --config, --base-dir. Runtime: --cuda-visible-devices, --dry-run, --parallel (informational only). See --help for argument values.
python scripts/benchmark/run_benchmark.py --experiment configs/02protocols/experiments/prototype_1shot.yaml
```

- Runs the 18 encoders and dataset protocols in [prototype_1shot.yaml](../configs/02protocols/experiments/prototype_1shot.yaml) with seed 42. Each episode uses one labeled support patient.
- Metrics are written to `03reports/prediction_qc/prototype_1shot_baseline_metrics.csv` under the data root.

## Few-shot (3-shot and 5-shot)

```bash
# Transform: runtime_baseline.yaml, ...
# Experiment: prototype_fewshot.yaml, ...
python scripts/benchmark/run_benchmark.py --experiment configs/02protocols/experiments/prototype_fewshot.yaml
```

- Evaluates DINOv2 on the lung field task at both shot counts using the same five-patient support pool and seed 42.
- Both results are written to `03reports/prediction_qc/prototype_fewshot_baseline_metrics.csv`.

## Stability analysis

- **Transform:** [stability_q_scale_0_9.yaml](../configs/02protocols/runtime_transforms/stability_q_scale_0_9.yaml) scales the query by 0.9 on the original canvas and leaves the support unchanged.
- **Experiment:** [stability_lung.yaml](../configs/02protocols/experiments/stability_lung.yaml) applies this transform to 1-shot lung field segmentation with DINOv2 (seed 42). The comments beside `runtime_transform` list all supported files.

```bash
# Transform: stability_q_scale_0_9.yaml, runtime_baseline.yaml, ...
# Experiment: stability_lung.yaml, ...
python scripts/benchmark/run_benchmark.py --experiment configs/02protocols/experiments/stability_lung.yaml
```

For the baseline comparison, change only the transform filename to `runtime_baseline.yaml` and rerun the same command. The two metrics files are saved separately in `03reports/prediction_qc/`.

## Concept segmentation (SAM3, MedSAM3)

```bash
# Experiment: sam3_concept_text.yaml, medsam3_concept_text.yaml, ...
python scripts/benchmark/run_benchmark.py --experiment configs/02protocols/experiments/sam3_concept_text.yaml
python scripts/benchmark/run_benchmark.py --experiment configs/02protocols/experiments/medsam3_concept_text.yaml
```

- SAM3 and MedSAM3 use the same dataset protocols and seed for text-prompted segmentation.

