# Master thesis: tree crown detection and downstream forest metrics

Scripts for the experiments of my master thesis *"Evaluation of Tree Crown Delineation Models
for Downstream Inventory Outputs"*.

> Theen, S. (2026). Evaluation of Tree Crown Delineation Models for Downstream Inventory Outputs.
> Master's thesis, Forest Information Technology, Eberswalde University for Sustainable Development
> (HNEE) and Warsaw University of Life Sciences (WULS–SGGW).
> Supervisors: Prof. Dr. Luis Carlos Miranda, Dr. Sebastian Schnell.

The full text is available on request.

## Key findings

From the text of the thesis:

- The quality of the crown outlines (mIoU) was a more informative predictor of downstream accuracy than
  recall alone: errors in the crown geometry carried over into the features and into the allometric estimates.
- Models with higher mIoU gave lower errors in the estimated diameter at breast height (DBH) and more
  stable downstream results.
- Detection accuracy was higher in the conifer tiles (pine, Douglas fir) than in the beech tile, consistent
  with more crown overlap and less clear crown boundaries in beech.
- DeepTrees was part of the detection comparison only. Because of its near-zero detection performance on
  the held-out trees, Pipeline 2 and the allometry use Detectree2 and TCD.

The thesis compares three deep-learning models for delineating individual tree crowns in UAV
imagery, and then tests how well the detected crowns can be used further: for tree species,
tree condition, height and diameter at breast height (DBH).

## Study data

- **Britz research site.** Three UAV tiles, one per dominant species: pine, Douglas fir, beech.
- **Marteloscope plot.** An additional reference plot, evaluated with separate scripts
  (`*_martel`).
- **Inputs:**
  - RGB orthophoto;
  - NIR band (20 cm);
  - canopy height model (CHM = surface model − terrain model).
- **Ground truth.** Manually delineated crown polygons with species, condition, and field-measured
  height and DBH:

| Set | Crown polygons | Use |
|---|---|---|
| Training / validation | 482 | model training |
| Test | 80 | evaluation; tree-level split within the same tiles |

Training and test trees come from the same three tiles; the split is made at tree level. The test
therefore shows how the models transfer to unseen trees of the same stands and the same image
acquisition, not to other stands, sites or sensors.
| Total | 562 | three tiles: pine 292, Douglas fir 173, beech 97 |

A merged attribute table adds polygon area and crown radius to the ground truth and is the
basis for the DBH models.

The raw data are not included. The expected file layout is described in
[`data_description/DATA_STRUCTURE.md`](data_description/DATA_STRUCTURE.md).

## Workflow

```
Pipeline 1: crown detection           R: matching & detection metrics
  Detectree2 (Mask R-CNN)  ─┐
  TCD (U-Net)              ─┼─> crown polygons ─> object-based matching with GT (IoU ≥ 0.3)
  DeepTrees                ─┘                     precision, recall, F1, mean IoU
                                                     │
Pipeline 2: per-crown modelling  <───────────────────┘
  feature extraction (RGB, NIR, CHM) -> species & condition classifier (random forest)
  -> height from CHM, species-specific DBH allometry
                                                     │
R: final statistics  <───────────────────────────────┘
```

### 1. Crown detection (`pipeline1_tree_detection/`)

All three models were trained on the same tiles with the same batch size (4) and learning rate
(1e-4). A fixed random seed (42) was set for TCD and DeepTrees; augmentation followed the
defaults of each framework.

| Model | Framework | Scripts | Ran on |
|---|---|---|---|
| Detectree2 | Mask R-CNN (detectron2) | `detectree2/detectree2_train_instances_v4.3.1.py`, `detectree2/detectree2_infer_instances_to_gpkg_for_v4.3.1.py` | local |
| TCD | U-Net, [TreeCrownDelineation](https://github.com/AWF-GAUG/TreeCrownDelineation) | `tcd_unet/training_tcd_rgb_v2.1.py`, `tcd_unet/inference.py` | local |
| DeepTrees | DeepTrees | not included | cluster |

All inference scripts write the crown polygons as GeoPackage.

For Mask R-CNN the IoU during training is not logged by default. Running the COCO evaluator on the
full validation set ran out of memory. The Detectree2 training script therefore computes train
and validation IoU in its own hook.

### 2. Detection metrics (`r_analysis/`)

| Step | Script | Output |
|---|---|---|
| Training curves for all three models | `training_diagnostics/train_compare.R` | loss and IoU curves |
| Matching detections to GT, separately for the training and test GT | `inference_comparison/inference_compare_1.R` | CSV with TP/FP/FN, precision, recall, mean IoU; GPKG with matched crowns |
| Comparison across models, species and GT sets | `inference_comparison/inference_compare_2.R` | tables and figures |
| The same for the Marteloscope plot | `inference_compare_1_martel.R`, `inference_compare_2_martel.R` | |

The matched crowns (true positives) are the input for Pipeline 2.

### 3. Per-crown modelling (`pipeline2_feature_modelling/`)

**Feature extraction** (`feature_extraction/feature_extractor.py`). For each crown polygon the
script computes:
- band statistics (mean, sd, percentiles, skewness, kurtosis);
- vegetation indices (NDVI, GNDVI, SAVI, VARI, EVI, MSI, NDWI);
- GLCM texture;
- crown geometry and CHM height.

**Classifiers** (`classification/`):
- `art_zustand_klassifikator.py` trains random forests for species (`ba`, Baumart) and for
  condition (`zustand`), with SMOTE for class balance.
- `chm_klassifikator.py` trains a regression for tree height.

**Integration** (`integration/multimethod_integration.py`, `_martel.py` for the Marteloscope).
This script runs feature extraction, classification and the DBH estimate for each detection
method. DBH comes from a species-specific log-log allometry with height and crown area:

  ln(DBH) = α + β_h · ln(h) + β_c · ln(A)

The parameters were fitted on the ground-truth trees.

DeepTrees is only part of the detection comparison. Pipeline 2 and the allometry use TCD and
Detectree2.

### 4. Final statistics (`r_analysis/allometry/`)

- `allometric_compare.R`: predicted vs. measured height, crown area and DBH, per method and tile.
- `scatter_height_dbh.R`: correlation overview.
- `scatter_martel.R`: the same for the Marteloscope plot.

## Repository layout

```
pipeline1_tree_detection/     detectree2/, tcd_unet/
pipeline2_feature_modelling/  feature_extraction/, classification/, integration/
r_analysis/                   training_diagnostics/, inference_comparison/, allometry/
environment/                  pip requirements per environment, R sessionInfo
data_description/             expected input/output data
```

## Environments

The models need incompatible library versions, so separate environments were used:

| File | Used for |
|---|---|
| `requirements_pipe1_detectree2.txt` | Detectree2 training and inference |
| `requirements_pipe1_tcd_training.txt` | TCD training (older PyTorch 1.12 / Lightning 1.2) |
| `requirements_pipe1_tcd_inference.txt` | TCD inference |
| `requirements_pipe1_deeptrees.txt` | DeepTrees |
| `requirements_pipe2.txt` | Pipeline 2 |
| `sessionInfo_R.txt` | R analyses |

## Related projects

- [forest-diversity-drought](https://github.com/abraxasaurum/forest-diversity-drought): exploratory
  pilot on forest diversity and drought. Module 1 uses the crown polygons of this thesis to look at
  crown structure metrics.
- [forest-drought-radar-hessen](https://github.com/abraxasaurum/forest-drought-radar-hessen): canopy
  loss, radar and optical signals in the forests of Hessen.

## Notes

- Input and output paths are set at the top of each script and point to my local folders. They
  have to be adapted before running anything.
- The scripts were run one after another in the order above. They are research code, not a
  packaged tool.
- The files in `environment/` are local exports of the environments used (pip freeze). Many entries point
  to local conda build directories (`package @ file:///...`), so the files are not portable as they are;
  they document the versions used.
- `tcd_unet/inference.py` is adapted from the TreeCrownDelineation repository, and the Detectree2
  scripts build on [detectree2](https://github.com/PatBall1/detectree2).
