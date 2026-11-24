"""Shared MICS query geometry, evaluation and persistence for SAM3 concept methods."""
import json
import time

import numpy as np
import torch
from PIL import Image


def pil_rgb(image):
    image = image.detach().cpu()
    if image.shape[0] == 1:
        image = image.repeat(3, 1, 1)
    if image.shape[0] != 3:
        raise ValueError("SAM3 requires 1 or 3 input channels")
    pixels = image.clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).numpy()
    return Image.fromarray(pixels)

def run_query(predict_slice, method, ep, paths, transform, device, debug_cfg, metric_names,
              input_channel_metadata, *, evaluation_slices=None, reference_transform=None):
    from mics.inference import benchmark_adapter as b

    channels = (input_channel_metadata or {}).get("indices")
    label = b.read_image(paths.resolve(ep.query["label_path"]), as_label=True)
    query_image = b.read_image(paths.resolve(ep.query["image_path"]), as_label=False)
    is_volume = b._is_volume_label(label)
    slices = b._query_slices_for_volume(ep, label, debug_cfg) if is_volume else [ep.query.get("slice_idx")]
    if is_volume and evaluation_slices is not None:
        slices = list(evaluation_slices)
    if not slices:
        raise b.EmptyEvaluationSlicesError(f"No evaluation slices: {ep.episode_id}")
    prediction = np.zeros_like(label.array, dtype=np.uint8)
    slice_metadata = []
    b._cuda_sync_if_needed(device)
    start = time.perf_counter()
    for z in slices:
        array = b._extract_slice(query_image.array, z, channel_indices=channels)
        image, _ = transform.image(array)
        gt_slice = b.apply_label_rule(b._extract_slice(label.array, z),
                                     ep.query.get("mask_rule", ep.target_label_rule))
        _, mask_state = transform.mask(gt_slice)
        pred, metadata = predict_slice(image)
        pred = transform.inverse_mask(pred, mask_state)
        if is_volume:
            b._assign_volume_slice(prediction, z, pred)
        else:
            prediction = pred
        slice_metadata.append({"slice_idx": z, "num_instances": metadata["num_instances"]})
    b._cuda_sync_if_needed(device)
    latency_ms = (time.perf_counter() - start) * 1000
    gt = b.apply_label_rule(label.array, ep.query.get("mask_rule", ep.target_label_rule))
    if not is_volume and reference_transform is not None:
        reference_gt, reference_state = reference_transform.mask(gt)
        gt = reference_transform.inverse_mask(reference_gt, reference_state)
    eval_slices = slices if is_volume else ep.query.get("valid_slices", [])
    predicted_slices = slices if is_volume else ([slices[0]] if slices[0] is not None else [])
    pred_eval = b._mask_volume_to_eval_slices(prediction, slices) if is_volume else prediction
    gt_eval = b._mask_volume_to_eval_slices(gt, slices) if is_volume else gt
    spacing = label.spacing
    if not is_volume and reference_transform is not None:
        spacing = (1.0, 1.0)  # Match the original 2D prototype metric call.
    if is_volume and (not spacing or len(spacing) < gt.ndim):
        spacing = (1.0,) * gt.ndim
    metrics = b.calculate_seg_metrics(pred_eval, gt_eval, spacing=spacing, metrics=metric_names)
    case_metadata = {key: value for key, value in metadata.items() if key != "num_instances"}
    return prediction, metrics, latency_ms, predicted_slices, eval_slices, {
        **case_metadata, "method": method, "slices": slice_metadata,
        "input_channels": input_channel_metadata,
        "metric_region": "full_size_masked_eval_slices" if is_volume else "full_image",
        "reference_gt_roundtrip": not is_volume and reference_transform is not None,
    }


def run_dataset_protocols(*, cfg, paths, path_cfg, experiment_name, setup, writer,
                          csv_writer, csv_fieldnames, metric_names, dataset_protocols,
                          resolved_paths, reports_root, run_episode):
    """Independent runner using the benchmark's sampling, metrics and writers."""
    from mics.inference import benchmark_adapter as b

    device = torch.device(str(setup.get("device", "cuda")))
    debug = cfg.get("debug") or {}
    model = None
    save_limit = b._prediction_save_limit(cfg)
    counters = {}
    episode_dir = b._episode_output_dir(cfg, paths, experiment_name)
    runtime_experiment = dict(cfg)
    runtime_experiment.setdefault("runtime_transform", "configs/02protocols/runtime_transforms/runtime_baseline.yaml")

    entries = cfg["datasets"]
    if debug.get("max_tasks", 0):
        entries = entries[:int(debug["max_tasks"])]
    for entry in entries:
        protocol_path = b.resolve_config_path(entry["config"], path_cfg.repo_root)
        protocol = b.load_yaml(protocol_path)
        schema_path = b.resolve_config_path(protocol["schema"], path_cfg.repo_root)
        schema = b.load_schema(schema_path, base_dir=paths.base_dir, repo_root=path_cfg.repo_root, mics_cfg=path_cfg)
        channels = b.resolve_input_channel_metadata(protocol, schema)
        manifest = b._resolve_manifest_path(paths, protocol, schema_modality=schema.modality)
        records = b.ManifestStore(manifest).read()
        dataset_protocols.append(protocol)
        resolved_paths.update({str(protocol_path): b._hash_file(protocol_path),
                               str(schema_path): b._hash_file(schema_path),
                               str(manifest): b._path_stat_fingerprint(manifest)})
        runtime, stability = b._load_runtime_and_stability(paths, protocol, runtime_experiment)
        if stability["stability_setting"] != "baseline":
            raise ValueError("SAM3 concept protocols require baseline inference")
        # Upstream owns spatial resizing; retain only MICS intensity preprocessing.
        runtime["letterbox"] = {"enabled": False}
        rules = b._load_intensity_preprocess_rules(paths, runtime)
        runtime["intensity_spec"] = b._resolve_intensity_spec_for_dataset(
            dataset_name=str(schema.dataset_name), modality=str(schema.modality), runtime_cfg=runtime, rules=rules,
        )
        transform = b.RuntimeTransform(runtime)
        for seed in cfg.get("seeds", [0]):
            split = b._load_split(paths, path_cfg, protocol["dataset"], seed)
            if debug.get("enabled") and debug.get("ignore_split"):
                split = None
            for shot in cfg.get("shots", [1]):
                if int(shot) != 1:
                    raise ValueError("This comparison protocol uses one-shot reference episodes")
                max_folds = cfg.get("max_folds", setup.get("max_folds"))
                if debug.get("enabled") and debug.get("max_folds"):
                    max_folds = int(debug["max_folds"])
                episodes = b._build_episodes_for_protocol(
                    records, protocol, num_shots=1, seed=seed, split=split,
                    max_folds=max_folds, dimension=schema.dimension,
                    max_support_slices_per_patient=debug.get("max_support_slices_per_patient"),
                    support_pool_size=int(cfg.get("support_pool_size") or cfg.get("n") or 1),
                    support_pool_n=cfg.get("support_pool_n"), support_folds=cfg.get("support_folds"),
                    num_support_folds=cfg.get("num_support_folds"),
                    query_exclusion_scope=cfg.get("query_exclusion_scope", "nested_support_pool"),
                    shot=1, query_num=cfg.get("query_num"),
                    query_sort_policy=cfg.get("query_sort_policy", "pid_lex"),
                    support_subset_policy=cfg.get("support_subset_policy", "center"),
                    support_mode=cfg.get("support_mode", "patient_shot"),
                )
                episodes = b._apply_debug_limits(episodes, debug)
                episode_path = episode_dir / f"{protocol['dataset']}_{protocol['task']}_1shot_seed{seed}.jsonl"
                b.EpisodeStore(episode_path).write(episodes)
                resolved_paths[str(episode_path)] = b._hash_file(episode_path)
                b._write_fold_audit_rows(cfg=cfg, paths=paths, setup=setup, protocol=protocol,
                                         seed=int(seed), num_shots=1, episodes=episodes)
                episodes, _ = b._filter_resume_episodes(
                    episodes=episodes, reports_root=reports_root, setup=setup, writer=writer,
                    csv_writer=csv_writer, csv_fieldnames=csv_fieldnames,
                )
                if episodes and model is None:
                    model = b._load_model(setup, setup.get("model_cfg_filename")).to(device).eval()
                for ep in episodes:
                    pred, metrics, latency, predicted, evaluated, metadata = run_episode(
                        model, ep, paths, transform, device, debug, metric_names, channels,
                    )
                    prediction_path = "SKIPPED_NOT_SAVED"
                    if b._should_save_prediction(save_limit=save_limit, counters=counters,
                                                 episode=ep, setup=setup, stability_setting="baseline"):
                        saved = writer.save(
                            case_id=ep.query["case_id"], dataset=ep.dataset, task=ep.task,
                            prediction=pred, canonical_label_path=ep.query["label_path"],
                            label_rule=ep.query.get("mask_rule", ep.target_label_rule),
                            runtime_transform=runtime, tta={"enabled": False}, stability_setting="baseline",
                            eval_slices=evaluated, predicted_slices=predicted, slice_idx=ep.query.get("slice_idx"),
                            inference_metadata=metadata, output_subdir=b._fold_output_subdir(ep),
                        )
                        prediction_path = str(saved.relative_to(paths.base_dir))
                    row = {"model": setup["name"], "episode_id": ep.episode_id,
                           "dataset": ep.dataset, "task": ep.task, "case_id": ep.query["case_id"],
                           "latency_ms": latency, "prediction_path": prediction_path,
                           "predicted_slices": json.dumps(predicted), "eval_slices": json.dumps(evaluated),
                           "metric_slices": json.dumps(predicted or evaluated), **metrics}
                    csv_writer.writerow(row)
                    b._write_fold_metrics_row(reports_root=reports_root, setup=setup, episode=ep,
                                              fieldnames=csv_fieldnames, row=row)


def episode_runner(method):
    if method in ("sam3_concept_text", "medsam3_concept_text"):
        from mics.task_heads.sam3_concept_text.sam3_concept import run_episode
    else:
        raise KeyError(method)
    return run_episode
