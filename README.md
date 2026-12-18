# hwleak: writer-identity leakage and dataset confounds in handwriting biomarkers of Parkinson's disease

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25379237.svg)](https://doi.org/10.5281/zenodo.25379237)

Code for the paper *Writer identity leakage and dataset confounds in handwriting analysis for Parkinson's disease
detection* (A. Bensefia, Pattern Recognition, under review).

The code audits the three public benchmarks PaHaW, HandPD and NewHandPD, and reproduces every table and figure of the
paper. All results are computed from saved per-sample predictions. Tables can therefore be rebuilt, and new
statistics added, without retraining any model.

## Installation

Python 3.10 or later.

```bash
pip install -r requirements.txt
```

The networks run on a CUDA GPU, on the GPU of Apple-silicon Macs (MPS) or on the CPU. Only the networks need PyTorch.

## Data

The datasets are not redistributed. They must be obtained from their authors:

- **HandPD** and **NewHandPD**: from the HandPD project page of São Paulo State University (UNESP).
- **PaHaW**: from its authors, on request.

Set the three dataset folders and an output folder in `configs/paths.yaml`. The expected layout of each release is
described at the top of `hwleak/manifest.py`.

## Reproducing the paper

```bash
bash run_all.sh configs/paths.yaml
```

Every run is written to disk as soon as it finishes and is skipped when the script starts again, so an interrupted
job can simply be restarted. The feature-based pipelines need a few hours on a laptop CPU. The networks need about a
day on one GPU. The calibrated age test (step 19) needs several hours of CPU time.

To test the installation without the real data, use the synthetic PaHaW-format dataset:

```bash
python scripts/00_make_synthetic.py --out synthetic/PaHaW
# set output_dir and datasets.pahaw.root in a copy of configs/paths.yaml, keep only the pahaw entry, then:
python scripts/01_build_manifest.py --config my.yaml
python scripts/02_make_splits.py --config my.yaml
python scripts/02b_extract_features.py --config my.yaml
python scripts/03_run_audit.py --config my.yaml --dataset pahaw --pipelines P1_rf --seeds 0
python scripts/07_make_tables.py --config my.yaml
```

On this synthetic data each writer has a strong personal style and patients have a weak tremor. The audit should
therefore show a large sample-wise accuracy and a subject-wise accuracy near chance.

## Pipelines

| Identifier | Model | Input |
| --- | --- | --- |
| `P1_svm`, `P1_rf` | RBF support vector machine, random forest | handcrafted features |
| `P2_xgb` | gradient-boosted trees (XGBoost) | handcrafted features |
| `P4` | ResNet-50, ImageNet initialization, fine-tuned | drawings (HandPD, NewHandPD) |
| `P8` | 1D CNN followed by a bidirectional GRU | pen signals (PaHaW, NewHandPD) |

Hyperparameters of the feature-based pipelines are chosen on an inner validation split that follows the outer
protocol (`hwleak/classical.py`, `hwleak/splits.py`). Networks use early stopping on participant-level balanced accuracy
of an inner validation split (`hwleak/deep/train.py`).

Under both protocols, one sample per participant and task is withheld from network training for the writer probe.
In sample-wise runs, the same fraction is then completed at random, so the two protocols train on the same number of
samples (`hwleak/splits.py: matched_holdout`).

## Steps, outputs and where they appear in the paper

All outputs are written to `output_dir`. Tables are in `output_dir/tables/`, figures in `output_dir/figures/`.

| Step | Script | Main output | Paper |
| --- | --- | --- | --- |
| 1 | `01_build_manifest.py` | `manifest_<dataset>.csv`, `tables/within_duplicates_<dataset>.csv` | Sections 3.2–3.3, Table S1 |
| 1b | `01b_check_overlap.py` | `overlap_subjects_handpd_newhandpd.csv` | Section 3.3 |
| 1c | `01c_dataset_report.py` | `tables/table2_datasets.csv` | Table 2 |
| 1d | `01d_within_near_duplicates.py` | `tables/within_near_duplicates.csv` | Table S3 |
| 2 | `02_make_splits.py` | `splits_<dataset>.csv` (sample-wise and subject-wise, 5 folds, seeds 0–4) | Section 4.3 |
| 2b | `02b_extract_features.py` | `features_<dataset>.csv` | Section 4.2 |
| 3 | `03_run_audit.py` | `predictions/audit/*.csv` | Table 4, Fig. 2 |
| 4a | `04a_frozen_embeddings.py` | `emb_frozen_<dataset>.npz`, `emb_random_<dataset>.npz` | Sections 4.4, 5.3 |
| 4 | `04_run_probes.py` | `tables/probes_writer.csv`, `tables/probes_representation.csv` | Table 5 |
| 5 | `05_run_wade.py` | `predictions/wade/*.csv` | Table 8, Fig. 3, Table S7 |
| 6 | `06_run_crossdataset.py` | `predictions/cross/*.csv` | Table 9, Fig. 4 |
| 7 | `07_make_tables.py` | `tables/table4_*.csv`, `tables/table8_adversarial_subjectlevel.csv`, `tables/table9_cross_subjectlevel.csv` | Tables 4, 8, 9 |
| 9 | `09_age_control.py` | `tables/age_only_baseline.csv`, `tables/age_matched_pairs_<dataset>.csv` | Table 6 |
| 11 | `11_age_adjusted.py` | `tables/age_adjusted.csv` (uncalibrated χ² statistic) | Table 7 |
| 12 | `12_make_age_matched_datasets.py` | age-matched cohorts `<dataset>agem` | Table 6 |
| 13 | `13_make_random_subsets.py` | 20 random cohorts `<dataset>rs<k>` of the same size | Table S6 |
| 14 | `14_size_control_summary.py` | `tables/size_control.csv` | Table S6 |
| 15 | `15_duplicate_sensitivity.py` | `tables/duplicate_sensitivity.csv`, `figures/duplicate_examples.png` | Table S2, Fig. S1 |
| 16 | `16_frozen_diagnosis.py` | `predictions/controls/*.csv` | Section 5.3, Table 5 |
| 17 | `17_pahaw_participant.py` | participant-level PaHaW cohort `pahawpart` | Section 5.1 |
| 18 | `18_check_feature_rows.py` | `tables/feature_row_check.csv` | Table S4 |
| 19 | `19_age_crt.py` | `tables/age_crt.csv` (calibrated p-values) | Table 7 |
| 20 | `20_statistics.py` | `tables/stats_*.csv` (Wilcoxon, paired comparisons with ERM, identity controls, matched pairs, transfer intervals) | Sections 5.1–5.6 |
| 21 | `21_check_ids_and_rate.py` | printed report | Sections 3.2, 6.4 |
| 22 | `22_make_figures.py` | `figures/Figure_2–4.{pdf,png}` | Figs. 2–4 |

`run_all.sh` runs the steps in the required order.

## Data curation

The curation rules of Section 3.2 are applied before any split:

- **Duplicated participant.** NewHandPD codes that share clinic number, diagnosis, sex and age are merged into one
  participant (P2 and P26).
- **Exact copies.** Files whose decoded content is identical are kept once, under the lower participant code
  (`hwleak/dedup.py`).
- **Circle images.** NewHandPD circle images are excluded, because they are the controls' circles stored under patient
  names.
- **Spiral feature rows.** The patient rows of `NewSpiral.csv`, which carry meander file names, are assigned to the
  spiral drawings. Step 18 checks this decision.
- **Shared participants.** Participants found in both HandPD and NewHandPD are excluded from the cross-dataset test
  sets (step 6).

HandPD images are grouped into participants by the number in their file names. This gives 92 groups of eight
drawings, which matches the 92 individuals reported for the dataset.

## Notes

- **Pen sampling rate.** The NewHandPD release does not state the sampling rate of its pen. `newhandpd_fs` is set to
  100 Hz, but the length of the recordings suggests about 1 kHz (step 21 prints the lengths). The rate only changes
  how the spectral pen features are labelled: their 3–7 Hz and 7–15 Hz bands, peak frequency and duration scale with
  it. It does not change the classifiers or the recurrent network, which resamples every signal.
- **GPU determinism.** Seeds fix the initialization and the order of the data, but GPU training is not bit-wise
  deterministic. Network results can therefore differ slightly between machines. The paper reports the standard
  deviation over seeds.
- **Image preprocessing.** `--preproc minimal` (pad to square and resize) is used within a dataset. `--preproc
  harmonized` (Otsu binarization, cropping, stroke-width normalization) is used for cross-dataset transfer.
- **Batch size.** `HWLEAK_BATCH=16` lowers GPU memory use. `HWLEAK_EPOCHS` changes the maximum number of epochs, and
  is meant for quick tests only.

## Licence and citation

The code is released under the MIT licence (see `LICENSE`). If you use it, please cite the paper (see
`CITATION.cff`).
