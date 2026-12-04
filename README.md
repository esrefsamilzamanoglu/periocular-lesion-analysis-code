# Analysis code

Python calculation functions extracted from the analysis pipeline. Includes detection AP/FROC, patient-cluster bootstrap, paired contrasts, rating agreement, binary/ordinal mixed-effects likelihoods, DINOv2 feature extraction and change maps, bounding-box summaries, and prompt ranking.

Install dependencies with `python -m pip install -r requirements.txt`. Run synthetic checks with `python -m unittest discover -s tests` from the repository root.

- `analysis_code/detection.py`: COCO xywh boxes; each record supplies `image_id`, `patient_id`, `ground_truth`, and `predictions` (category ID, bbox, confidence score). `CompiledDetections.evaluate()` calculates detection metrics; `bootstrap_bundles` performs paired patient resampling.
- `analysis_code/cluster_statistics.py`: whole-cluster weights, exact multiplicity-weighted Spearman/AUROC, paired mean contrasts and Benjamini–Hochberg adjustment. All observations in one cluster receive the same resampling multiplicity. Supply repetition count and random seed explicitly.
- `analysis_code/reliability.py`: agreement and ICC from contingency tables, binary artifact agreement and finite-replicate percentile intervals. Undefined statistics remain undefined.
- `analysis_code/mixed_effects.py`: `Mixed` and `AdaptiveMixed` provide the negative log likelihood and gradient through `fg`, initial parameters through `init`. Input is a balanced pandas DataFrame with `patient_id`, template index 0–8 and seed index 0–2. Binary outcome is `strict_success`; ordinal outcomes use two columns `<outcome>_score_r1/r2` containing scores 1–5. Patient counts are inferred. Use SciPy L-BFGS-B with `jac=True`, and check convergence and quadrature sensitivity. This module exposes likelihood calculations, not a complete fitting/reporting workflow.
- `analysis_code/dino_maps.py`: normalized layerwise patch features and aligned/local cosine change maps. Supply a local DINOv2 checkout and compatible weights to `DinoV2PatchExtractor`; no weights are downloaded automatically.
- `analysis_code/dino_regions.py`: exact rectangle-union area fractions, spatial change summaries and global/patch feature pooling.
- `analysis_code/prompt_ranking.py`: grouped score and success-rate summaries; selection of eligible training observations is the caller's responsibility.

The extracted calculation functions retain the original algorithms. Local file-loading and report-generation wrappers are omitted. Cluster helpers expose the resampling calculations as functions; mixed-effects cluster dimensions are inferred instead of hardcoded. Synthetic tests use fabricated examples only.
