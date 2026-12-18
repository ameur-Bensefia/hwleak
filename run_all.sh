#!/usr/bin/env bash
# Reproduces every result of the paper. Each run is saved as soon as it finishes and skipped when the script is
# started again, so an interrupted run can simply be restarted.
#     bash run_all.sh [configs/paths.yaml]
set -euo pipefail
CFG=${1:-configs/paths.yaml}
S5="0 1 2 3 4"
S3="0 1 2"
FEAT="P1_svm P1_rf P2_xgb"
D=20   # random subsets for the size control

echo "== 1. Data: manifests with exact-copy removal, overlap between releases, splits, features"
python scripts/01_build_manifest.py          --config "$CFG"
python scripts/01c_dataset_report.py         --config "$CFG"
python scripts/01b_check_overlap.py          --config "$CFG"
python scripts/01d_within_near_duplicates.py --config "$CFG"
python scripts/15_duplicate_sensitivity.py   --config "$CFG"
python scripts/02_make_splits.py             --config "$CFG"
python scripts/02b_extract_features.py       --config "$CFG"
python scripts/17_pahaw_participant.py       --config "$CFG"
python scripts/18_check_feature_rows.py      --config "$CFG"
python scripts/21_check_ids_and_rate.py      --config "$CFG"

echo "== 2. Feature-based pipelines: leakage audit, age-matched cohorts, size control"
for DS in pahaw newhandpdsig newhandpd; do
  python scripts/03_run_audit.py --config "$CFG" --dataset "$DS" --pipelines $FEAT --seeds $S5
done
python scripts/03_run_audit.py --config "$CFG" --dataset pahawpart --pipelines $FEAT --protocols subject --seeds $S5
python scripts/09_age_control.py --config "$CFG"
python scripts/12_make_age_matched_datasets.py --config "$CFG"
for DS in newhandpdagem newhandpdsigagem pahawagem; do
  python scripts/03_run_audit.py --config "$CFG" --dataset "$DS" --pipelines $FEAT --protocols subject --seeds $S5
done
python scripts/13_make_random_subsets.py --config "$CFG" --draws $D
for K in $(seq 0 $((D - 1))); do
  for DS in "newhandpdrs$K" "newhandpdsigrs$K"; do
    python scripts/03_run_audit.py --config "$CFG" --dataset "$DS" --pipelines $FEAT --protocols subject --seeds $S5
  done
done

echo "== 3. Networks: leakage audit, identity-only network, frozen controls"
python scripts/03_run_audit.py --config "$CFG" --dataset newhandpd    --pipelines P4 --seeds $S3
python scripts/03_run_audit.py --config "$CFG" --dataset handpd       --pipelines P4 --seeds $S3
python scripts/03_run_audit.py --config "$CFG" --dataset pahaw        --pipelines P8 --seeds $S3
python scripts/03_run_audit.py --config "$CFG" --dataset newhandpdsig --pipelines P8 --seeds $S3
for DS in newhandpd handpd; do
  python scripts/03_run_audit.py --config "$CFG" --dataset "$DS" --pipelines P4 --identity-only --seeds $S3
  python scripts/04a_frozen_embeddings.py --config "$CFG" --dataset "$DS"
  python scripts/04a_frozen_embeddings.py --config "$CFG" --dataset "$DS" --weights random
done
python scripts/16_frozen_diagnosis.py --config "$CFG"

echo "== 4. Adversarial variants and sensitivity grid"
for X in "newhandpd P4" "handpd P4" "pahaw P8" "newhandpdsig P8"; do
  set -- $X
  python scripts/05_run_wade.py --config "$CFG" --dataset "$1" --pipelines "$2" \
      --variants erm dann controls_only wade_nocon wade --seeds $S3
done
for X in "newhandpd P4" "newhandpdsig P8"; do
  set -- $X
  python scripts/05_run_wade.py --config "$CFG" --dataset "$1" --pipelines "$2" \
      --variants wade wade_nocon dann --lam-max 0.1 1.0 --seeds $S3
  python scripts/05_run_wade.py --config "$CFG" --dataset "$1" --pipelines "$2" --variants wade --alpha 1.0 --seeds $S3
done

echo "== 5. Cross-dataset transfer"
for T in spiral meander; do
  python scripts/06_run_crossdataset.py --config "$CFG" --train newhandpd --test handpd --task $T \
      --pipelines P4 --variants erm dann wade --seeds $S3 --exclude-from test
done
python scripts/06_run_crossdataset.py --config "$CFG" --train newhandpd --test handpd --task spiral \
    --pipelines P4 --variants erm --seeds $S3 --keep-shared
python scripts/06_run_crossdataset.py --config "$CFG" --train newhandpd handpd --test pahaw --task spiral \
    --pipelines P4 --variants erm dann wade --seeds $S3

echo "== 6. Networks on the age-matched cohorts and on the random subsets"
python scripts/03_run_audit.py --config "$CFG" --dataset newhandpdagem    --pipelines P4 --protocols subject --seeds $S3
python scripts/03_run_audit.py --config "$CFG" --dataset newhandpdsigagem --pipelines P8 --protocols subject --seeds $S3
for K in $(seq 0 $((D - 1))); do
  python scripts/03_run_audit.py --config "$CFG" --dataset "newhandpdrs$K"    --pipelines P4 --protocols subject --seeds $S3
  python scripts/03_run_audit.py --config "$CFG" --dataset "newhandpdsigrs$K" --pipelines P8 --protocols subject --seeds $S3
done

echo "== 7. Calibrated age-adjusted test (CPU, several hours)"
python scripts/19_age_crt.py --config "$CFG" --B 200

echo "== 8. Probes, tables, statistics and figures"
python scripts/04_run_probes.py           --config "$CFG"
python scripts/07_make_tables.py          --config "$CFG"
python scripts/09_age_control.py          --config "$CFG"
python scripts/11_age_adjusted.py         --config "$CFG"
python scripts/14_size_control_summary.py --config "$CFG"
python scripts/20_statistics.py           --config "$CFG"
python scripts/22_make_figures.py         --config "$CFG"
echo "Done. Results are in the output_dir of $CFG."
