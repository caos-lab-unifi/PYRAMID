#!/bin/bash
# Run from the repo root:  bash scripts/figures/make_all.sh [scripts/figures/figures_config.json]
set -e
CFG=$(realpath "${1:-scripts/figures/figures_config.json}")
cd "$(dirname "$0")"
for f in data_audit fig1_design fig2_performance fig3_selection_bias fig4_ablation fig5_components_features fig6_survival \
         figS1_calibration_all figS2_rank_stability figS3_optimism_size figS4_search_budget figS5_one_se figS6_feature_recurrence figS7_survival_criteria figS8_metric_sensitivity \
         tables_supplementary tables_external tables_pdf tables_xlsx check_counts; do
	echo "== $f"; python $f.py -c "$CFG"
done
