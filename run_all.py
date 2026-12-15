"""
Runs the whole project in order, from the raw Excel file to the final models.

    python run_all.py                         # every stage
    python run_all.py preprocessing           # one stage
    python run_all.py analysis modeling       # several stages, in the order given
    python run_all.py --list                  # show the steps without running them

Stages: preprocessing, description, checks, analysis, modeling.
Each stage needs the outputs of the stages before it (see README.md).
Figures are saved to files and never opened in a window.
"""
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = "data/raw/UCMF(5).xls"

STAGES = {
    "preprocessing": [
        ["src/preprocessing/initial_cleaning/clean_data.py"],
        ["src/preprocessing/split_data.py"],
        ["src/preprocessing/biv_analysis/run_biv_pipeline.py"],
        ["src/preprocessing/finalize_rows.py"],
        ["src/preprocessing/ppa_bp_analysis/run_bp.py"],
        ["src/preprocessing/add_features.py"],
    ],
    "description": [
        ["src/data_description/numerical_summary.py"],
        ["src/data_description/categorical_summary.py"],
        ["src/data_description/heart_rate_limits.py"],
        ["src/data_description/numerical_preliminary_analysis.py", RAW],
        ["src/data_description/numerical_preliminary_analysis.py", "data/UCMF_cleaned.csv"],
        ["src/data_description/numerical_preliminary_analysis.py", "data/UCMF_final.csv"],
        ["src/data_description/numerical_preliminary_analysis.py", "data/UCMF_analysis.csv"],
        ["src/data_description/categorical_preliminary_analysis.py", RAW],
        ["src/data_description/categorical_preliminary_analysis.py", "data/UCMF_analysis.csv"],
    ],
    "checks": [
        ["src/preprocessing/biv_analysis/test_growth_scores.py"],
        ["src/analysis/check/data_inventory.py"],
        ["src/analysis/check/cleaned_overview.py"],
        ["src/analysis/check/numerical_checks.py"],
    ],
    "analysis": [
        ["src/analysis/bivariate_numerical/correlations.py"],
        ["src/analysis/bivariate_numerical/correlations_heatmap.py"],
        ["src/analysis/bivariate_categorical/categorical_vs_target.py"],
        ["src/analysis/bivariate_categorical/categorical_vs_target_plots.py"],
        ["src/analysis/bivariate_categorical/categorical_vs_categorical.py"],
        ["src/analysis/bivariate_categorical/numerical_vs_target.py"],
        ["src/analysis/bivariate_categorical/numerical_vs_categorical.py"],
        ["src/analysis/bivariate_categorical/missingness.py"],
        ["src/analysis/bivariate_categorical/sanity_checks.py"],
        ["src/analysis/feature_ranking/mutual_information.py"],
        ["src/analysis/feature_ranking/mutual_info_perm.py"],
        ["src/analysis/feature_ranking/mi_check.py"],
        ["src/analysis/feature_ranking/mRMR.py"],
        ["src/analysis/feature_ranking/plot_feature_ranking.py"],
        ["src/analysis/multivariate/pca.py"],
        ["src/analysis/multivariate/logistic_regression.py"],
        ["src/analysis/multivariate/clustering.py"],
    ],
    "modeling": [
        ["src/modeling/prepare_split.py"],
        ["src/modeling/train_test_rf.py"],
        ["src/modeling/feature_importance.py"],
        ["src/modeling/error_analysis.py"],
        ["src/modeling/svm_logistic.py"],
        ["src/modeling/robustness_checks.py"],
        ["src/modeling/bn_prepare.py"],
        ["src/modeling/bn_structure.py"],
        ["src/modeling/bn_evaluate.py"],
        ["src/modeling/bn_no_exam.py"],
    ],
}


def main():
    args = sys.argv[1:]
    show_only = "--list" in args
    chosen = [a for a in args if a != "--list"] or list(STAGES)
    unknown = [s for s in chosen if s not in STAGES]
    if unknown:
        sys.exit(f"Unknown stage(s): {', '.join(unknown)}. Choose from: {', '.join(STAGES)}")

    if not show_only and "preprocessing" in chosen and not os.path.exists(os.path.join(ROOT, RAW)):
        sys.exit(f"Raw data not found: put the hospital's Excel file at {RAW}")

    env = dict(os.environ, MPLBACKEND="Agg")
    for stage in chosen:
        print(f"\n===== {stage} =====")
        for step in STAGES[stage]:
            print(f"-> python {' '.join(step)}")
            if show_only:
                continue
            start = time.time()
            done = subprocess.run([sys.executable, *step], cwd=ROOT, env=env)
            if done.returncode != 0:
                sys.exit(f"Step failed ({' '.join(step)}), stopping here.")
            print(f"   done in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
