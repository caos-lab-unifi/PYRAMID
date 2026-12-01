#!/usr/bin/python3 env

import sys
import argparse

from PYRAMID import __version__
from .utils import CustomFormat


def main():

    parser = argparse.ArgumentParser(prog='PYRAMID', description='''PYthon Radiomics And Machine learnIng Data analysis''', epilog='''This program was developed by Simone Romagnoli at the Cancer Omics Laboratory at University of Florence. Extensive documentation is available at: https://pyramid-caos.readthedocs.io''', formatter_class=CustomFormat)

    subparsers = parser.add_subparsers(title='modules', dest='command', metavar='PILOT,NESTOR,PILOT_SURV,NESTOR_SURV,ENSEMBLE,SLIC,DaTrax,FS,HyPerTune,PREDICT,VIEWER')

    ## NESTOR ##

    parser_nestor = subparsers.add_parser('NESTOR', help='Leakage-safe nested cross-validation exploring the full radiomics pipeline search space')

    required = parser_nestor.add_argument_group('Required I/O arguments')

    required.add_argument('-i', '--input', help='TSV file containing pyradiomics feature-extracted data for the whole dataset', metavar='TSV', required=True)
    required.add_argument('-m', '--metadata', help='TSV file containing the label to be predicted', metavar='TSV', required=True)
    required.add_argument('-l', '--label', help='Label to be predicted', metavar='str', required=True)
    required.add_argument('-o', '--output', help='Output folder', metavar='DIR', required=True)
    required.add_argument('-j', '--json', help='JSON file with Machine Learning algorithm hyperparameter grids', metavar='JSON', required=True)

    additionals = parser_nestor.add_argument_group('Additional arguments')
    additionals.add_argument('--additional', help='TSV containing additional covariates', metavar='TSV')

    validation_group = parser_nestor.add_argument_group('Fixed external validation (optional)')
    validation_group.add_argument('--validation', help='TSV file containing pyradiomics feature-extracted data for a fixed, independent validation set. If given, the entire nested search (candidate generation, inner CV ranking, selection) runs within -i/--input alone, and this set is used exactly once, at the end, for a single held-out evaluation per selection criterion - it is never involved in any selection decision. --outer-n-splits/--outer-n-repeats are ignored when this is set.', metavar='TSV')
    validation_group.add_argument('-mv', '--metadata-validation', help='TSV file containing the label for the validation set (required if --validation is given)', metavar='TSV')
    validation_group.add_argument('--additional-validation', help='TSV containing additional covariates for the validation set', metavar='TSV')

    outer_group = parser_nestor.add_argument_group('Outer cross-validation')
    outer_group.add_argument('--outer-n-splits', help='Number of outer folds [5]', type=int, default=5, metavar='int')
    outer_group.add_argument('--outer-n-repeats', help='Number of outer repetitions [5]', type=int, default=5, metavar='int')

    inner_group = parser_nestor.add_argument_group('Inner cross-validation (used to rank and select candidates)')
    inner_group.add_argument('--inner-n-splits', help='Number of inner folds [3]', type=int, default=3, metavar='int')
    inner_group.add_argument('--inner-n-repeats', help='Number of inner repetitions [1]', type=int, default=1, metavar='int')

    # NOTE: these choices must be kept in sync with PYRAMID._engine.engine.TRANSFORMATIONS / SAMPLERS / FS_ALGORITHMS.
    # Hardcoded here (rather than importing the engine) so that `PYRAMID --help` does not pay the
    # sklearn/imblearn import cost - the engine is only imported lazily when NESTOR actually runs.
    space_group = parser_nestor.add_argument_group('Search space')
    space_group.add_argument('--transformations', help='Transformations to explore [all]', nargs='+',
                              choices=['none', 'scaler', 'normalize', 'mixture', 'robust', 'yeo-johnson', 'box-cox', 'quantile-uniform', 'quantile-normal'],
                              default=['none', 'scaler', 'normalize', 'mixture', 'robust', 'yeo-johnson', 'box-cox', 'quantile-uniform', 'quantile-normal'], metavar='str')
    space_group.add_argument('--samplers', help='Sampling algorithms to explore [all]', nargs='+',
                              choices=['none', 'SMOTE', 'ADASYN', 'SMOTETomek', 'SMOTEEN', 'AllKNN', 'CNN', 'RENN'],
                              default=['none', 'SMOTE', 'ADASYN', 'SMOTETomek', 'SMOTEEN', 'AllKNN', 'CNN', 'RENN'], metavar='str')
    space_group.add_argument('--fs-algorithms', help='Feature selection algorithms to explore individually [all]', nargs='+',
                              choices=['ANOVA', 'MI', 'RFECV_LR', 'RFECV_LR_L1', 'RFECV_LR_L2', 'RFECV_LR_EN', 'RFECV_Perceptron', 'RFECV_RF', 'RFECV_GB', 'RFECV_SVM', 'Lasso', 'ElasticNet', 'Agglomerative'],
                              default=['ANOVA', 'MI', 'RFECV_LR', 'RFECV_LR_L1', 'RFECV_LR_L2', 'RFECV_LR_EN', 'RFECV_Perceptron', 'RFECV_RF', 'RFECV_GB', 'RFECV_SVM', 'Lasso', 'ElasticNet', 'Agglomerative'], metavar='str')
    space_group.add_argument('--fs-consensus', help='Additionally evaluate the consensus of --fs-algorithms as one more candidate [False]', action='store_true')
    space_group.add_argument('--fs-consensus-min-support', help='Minimum number of algorithms that must agree on a feature for --fs-consensus [strict majority of the algorithms that did not fail on the fold]', type=int, default=None, metavar='int')
    space_group.add_argument('--fs-n-features-grid', help='Candidate feature counts searched by the inner CV for ANOVA/MI (and for their votes inside the consensus). A count at least as large as the number of features keeps them all [5 10 20 50]', nargs='+', type=int, default=[5, 10, 20, 50], metavar='int')
    space_group.add_argument('--fs-C-grid', help='Candidate regularization strengths searched by the inner CV for Lasso/ElasticNet [default: 50-point log-spaced sweep, 1e-5 to 1e5, same as the original FS.GridReg]', nargs='+', type=float, default=None, metavar='float')
    space_group.add_argument('--fs-features-per-cluster', help='Features kept per cluster for Agglomerative [5]', type=int, default=5, metavar='int')
    space_group.add_argument('-s', '--search', help='Whether to tune with Grid or Randomized search CV {GridSearchCV|RandomizedSearchCV} [RandomizedSearchCV]', choices=['GridSearchCV', 'RandomizedSearchCV'], default='RandomizedSearchCV', metavar='str')
    space_group.add_argument('--metric', help='Metric used to rank candidates and to score the RFECV feature selectors {f1|precision|recall|roc_auc|average_precision|balanced_accuracy} [f1]', choices=['f1', 'precision', 'recall', 'roc_auc', 'average_precision', 'balanced_accuracy'], default='f1', metavar='str')
    space_group.add_argument('--n-iter', help='Number of parameter settings sampled when --search is RandomizedSearchCV [20]', type=int, default=20, metavar='int')
    space_group.add_argument('--n-bootstrap', help='Patient-level bootstrap resamples for the final clinical-metrics 95%% CI (clinical_metrics_summary.tsv) [2000]', type=int, default=2000, metavar='int')
    space_group.add_argument('--ensemble-weighting', help='How to combine the selected models\' probabilities {uniform|linear|softmax} [uniform]. uniform = plain average (unchanged default behaviour). linear = weight proportional to inner_score. softmax = weight proportional to exp(inner_score / --ensemble-temperature), sharper than linear. Exploratory - not the default reported methodology; compare against uniform before treating results as final.', choices=['uniform', 'linear', 'softmax'], default='uniform', metavar='str')
    space_group.add_argument('--ensemble-temperature', help='Temperature for --ensemble-weighting softmax (ignored otherwise) [1.0]. Lower = more aggressive weighting toward the highest inner_score model(s); higher = closer to uniform.', type=float, default=1.0, metavar='float')
    space_group.add_argument('--threshold-selection', help='How to pick the classification threshold for the ensemble {fixed|prevalence|youden|clinical-cost} [fixed]. All four use ONLY the outer-training set, never the outer-test/validation set. fixed = 0.5 always. prevalence = the training set\'s positive-class proportion. youden = the point on the ROC curve (in-sample on the training set) maximising sensitivity+specificity-1. clinical-cost = 1/(1+cost_ratio), a declared-not-fit cutoff from --fn-fp-cost-ratio.', choices=['fixed', 'prevalence', 'youden', 'clinical-cost'], default='fixed', metavar='str')
    space_group.add_argument('--fn-fp-cost-ratio', help='Only used when --threshold-selection clinical-cost: how many times costlier a false negative is than a false positive [1.0] (1.0 reduces to the same threshold as fixed, 0.5).', type=float, default=1.0, metavar='float')
    space_group.add_argument('--calibrate-probabilities', help='Recalibrate the ensemble\'s predicted probabilities (Platt-style, fit on the outer-training set only) before applying --threshold-selection. Off by default.', action='store_true')

    selection_group = parser_nestor.add_argument_group('Selection criteria (computed in parallel from inner scores only)')
    selection_group.add_argument('--selection-criteria', help='Which selection criteria to compute [all]', nargs='+', choices=['top1', 'top5', 'top10', 'one-se'], default=['top1', 'top5', 'top10', 'one-se'], metavar='str')
    selection_group.add_argument('--one-se-simplicity', help='Which candidate of the one-SE band is the simplest {complexity|features} [complexity]. complexity = model complexity class first, then number of features; features = number of features only. The band is the same for both.', choices=['complexity', 'features'], default='complexity', metavar='str')

    sampling_group = parser_nestor.add_argument_group('Sampling parameters')
    sampling_group.add_argument('--sampling-strategy', help='Sampling percentage to resample the minority class [auto]', metavar="float|str", type=str, choices=[*map(lambda x: str(round(x * 0.1, 1)), range(0, 11))] + ['auto'] + ['all'], default='auto')
    sampling_group.add_argument('--neighbors', help='n neighbors to be used for sampling strategy [5]', metavar="int", type=int, default=5)

    transform_group = parser_nestor.add_argument_group('Transformation parameters')
    transform_group.add_argument('--robust-parameter', help='Quantile range for robust scaler', type=parse_robust_parameter, metavar='VAL1,VAL2', default=[25.0, 75.0])
    transform_group.add_argument('--n-quantiles', help='Number of quantiles for Quantile Transformation', type=int, default=100)

    other_group = parser_nestor.add_argument_group('Other arguments')
    other_group.add_argument('--seed', help='Seed for cross-validation and stochastic algorithms [None]', metavar="int", type=int, default=None)
    other_group.add_argument('-t', '--threads', help='Number of threads [1]', type=int, default=1, metavar='int')
    other_group.add_argument('-v', '--verbose', help='Enable scikit-learn Warnings messages [False]', action='store_true')

    expensive_group = parser_nestor.add_argument_group('Optional, expensive outputs (off by default)')
    expensive_group.add_argument('--save-models', help='Persist the selected pipeline(s) to disk (.sav, via joblib) for every outer fold x criterion. Off by default: can produce many large files when the search space and/or outer fold count is large [False]', action='store_true')
    expensive_group.add_argument('--full-fs-sweep', help='For each selected pipeline that uses --fs-consensus, additionally rerun on that fold\'s training data the standalone FS analysis of the consensus algorithms: the ranking and plots of every algorithm (FS.AlgorithmMapper) and the rank-threshold sweep that cross-validates the feature subsets which at least N algorithms rank within their top K (FS.FindNfeatures, with the rank threshold fixed at 20, the default of FS --rank). Descriptive only: it does not affect model selection or the reported metrics, and its cross-validation scores are optimistic because features are ranked on the same data. Off by default: very expensive [False]', action='store_true')
    expensive_group.add_argument('--export-candidate-pool', help='Write candidate_pool.tsv: every candidate explored per outer fold, with its inner CV score and component labels (transformation/sampling/FS/ML) - not just the selected winners. Needed for downstream component-enrichment analysis (comparing top-N vs the rest of the pool). Cheap (reuses already-computed inner scores, no extra fitting) but can still produce a large file for a big search space [False]', action='store_true')

    parser_nestor.set_defaults(func=run_subtool)

    ## NESTOR_SURV ##

    parser_nsurv = subparsers.add_parser('NESTOR_SURV', help='Leakage-safe survival pipeline search with the NESTOR design: everything fitted inside the inner CV of the training set, the test set used once')

    required = parser_nsurv.add_argument_group('Required I/O arguments')

    required.add_argument('-i', '--input', help='TSV file containing pyradiomics feature-extracted data for the training set (ptid column)', metavar='TSV', required=True)
    required.add_argument('-m', '--metadata', help='TSV file (ptid column) containing survival time and event of the training set', metavar='TSV', required=True)
    required.add_argument('--validation', help='TSV file containing pyradiomics feature-extracted data for the test set. Used exactly once, at the end, never for any selection decision', metavar='TSV', required=True)
    required.add_argument('-mv', '--metadata-validation', help='TSV file (ptid column) containing survival time and event of the test set', metavar='TSV', required=True)
    required.add_argument('-o', '--output', help='Output folder', metavar='DIR', required=True)
    required.add_argument('-j', '--json', help='JSON file with the survival model hyperparameter grids (keys parameters_RF, parameters_GB, parameters_CWGB, parameters_SSVM, optional parameters_CoxPH; see parameters.SURV.json)', metavar='JSON', required=True)

    outcome_group = parser_nsurv.add_argument_group('Outcome columns')
    outcome_group.add_argument('--time-col', help='Survival time column in -m/-mv [OS.time]', default='OS.time', metavar='str')
    outcome_group.add_argument('--event-col', help='Event column in -m/-mv, 0 = censored, anything else = event [OS.status]', default='OS.status', metavar='str')

    additionals = parser_nsurv.add_argument_group('Additional arguments')
    additionals.add_argument('--additional', help='TSV containing additional covariates for the training set, merged with the features', metavar='TSV')
    additionals.add_argument('--additional-validation', help='TSV containing additional covariates for the test set, merged with the features', metavar='TSV')

    clinical_group = parser_nsurv.add_argument_group('Clinical reference model (optional)')
    clinical_group.add_argument('--clinical', help='TSV (ptid column) with the clinical covariates of the training set (it can be the -m file itself)', metavar='TSV')
    clinical_group.add_argument('--clinical-validation', help='TSV (ptid column) with the clinical covariates of the test set (required with --clinical)', metavar='TSV')
    clinical_group.add_argument('--clinical-columns', help='Clinical covariates of the clinical Cox model, listed explicitly (required with --clinical)', nargs='+', default=None, metavar='str')
    clinical_group.add_argument('--clinical-ridge', help='Ridge penalty of the clinical Cox models [1e-4]', type=float, default=1e-4, metavar='float')

    # NOTE: choices kept in sync with PYRAMID._engine.engine.TRANSFORMATIONS and
    # NESTOR_SURV.SURV_FS / SURV_MODELS / SELECTION_CRITERIA (hardcoded, as for NESTOR,
    # so that `PYRAMID --help` does not import scikit-survival).
    space_group = parser_nsurv.add_argument_group('Search space')
    space_group.add_argument('--transformations', help='Transformations to explore [all]', nargs='+',
                              choices=['none', 'scaler', 'normalize', 'mixture', 'robust', 'yeo-johnson', 'box-cox', 'quantile-uniform', 'quantile-normal'],
                              default=['none', 'scaler', 'normalize', 'mixture', 'robust', 'yeo-johnson', 'box-cox', 'quantile-uniform', 'quantile-normal'], metavar='str')
    space_group.add_argument('--fs-algorithms', help='Feature selection to explore: none, vif (iterative VIF removal), univariate (top-k univariate Cox c-index), lasso, elasticnet (penalized Cox) [all]', nargs='+',
                              choices=['none', 'vif', 'univariate', 'lasso', 'elasticnet'], default=['none', 'vif', 'univariate', 'lasso', 'elasticnet'], metavar='str')
    space_group.add_argument('--models', help='Survival models to explore [all]', nargs='+',
                              choices=['CoxPH', 'RSF', 'GBS', 'CWGB', 'SSVM'], default=['CoxPH', 'RSF', 'GBS', 'CWGB', 'SSVM'], metavar='str')
    space_group.add_argument('--fs-n-features-grid', help='Candidate feature counts searched by the inner CV for univariate [5 10 20 30]', nargs='+', type=int, default=[5, 10, 20, 30], metavar='int')
    space_group.add_argument('--fs-alpha-grid', help='Candidate penalties for lasso/elasticnet, as fractions of the alpha_max of the data being fitted [0.5 0.2 0.1 0.05 0.02]', nargs='+', type=float, default=[0.5, 0.2, 0.1, 0.05, 0.02], metavar='float')
    space_group.add_argument('--vif-threshold', help='VIF threshold of the vif selector [5]', type=float, default=5.0, metavar='float')

    search_group = parser_nsurv.add_argument_group('Inner cross-validation and selection (training set only)')
    search_group.add_argument('--inner-n-splits', help='Number of inner folds, stratified on the event [3]', type=int, default=3, metavar='int')
    search_group.add_argument('--inner-n-repeats', help='Number of inner repetitions [3]', type=int, default=3, metavar='int')
    search_group.add_argument('-s', '--search', help='Whether to tune with Grid or Randomized search CV {GridSearchCV|RandomizedSearchCV} [RandomizedSearchCV]', choices=['GridSearchCV', 'RandomizedSearchCV'], default='RandomizedSearchCV', metavar='str')
    search_group.add_argument('--n-iter', help='Number of parameter settings sampled when --search is RandomizedSearchCV [5]', type=int, default=5, metavar='int')
    search_group.add_argument('--selection-criteria', help='Selection criteria, by mean inner c-index: top1/top5/top10 (top 1/5/10%% of the completed pipelines, averaged), one-se (simplest pipeline within one SE of the best, same rule as NESTOR), best (single best pipeline) [top1 top5 top10 one-se]', nargs='+', choices=['best', 'top1', 'top5', 'top10', 'one-se'], default=['top1', 'top5', 'top10', 'one-se'], metavar='str')
    search_group.add_argument('--primary-criterion', help='Pre-specified primary criterion [top1]', choices=['best', 'top1', 'top5', 'top10', 'one-se'], default='top1', metavar='str')
    search_group.add_argument('--one-se-simplicity', help='Which candidate of the one-SE band is the simplest {complexity|features} [complexity]. complexity = model complexity class first, then number of features; features = number of features only. The band is the same for both.', choices=['complexity', 'features'], default='complexity', metavar='str')

    eval_group = parser_nsurv.add_argument_group('Evaluation on the test set')
    eval_group.add_argument('--time-points', help='Times of the time-dependent AUC, in the units of --time-col (e.g. 2 5) [25th/50th/75th percentile of training event times]', nargs='+', type=float, default=None, metavar='float')
    eval_group.add_argument('--tau', help='Truncation time of Uno c-index [90th percentile of training follow-up]', type=float, default=None, metavar='float')
    eval_group.add_argument('--n-bootstrap', help='Patient-level bootstrap resamples of the test set for the 95%% CI [2000]', type=int, default=2000, metavar='int')
    eval_group.add_argument('--archetypes', help='Archetype risk groups (archetypes of the OOF training risk quartiles, threshold chosen by a sweep on the training set) [False]', action='store_true')
    eval_group.add_argument('--archetype-grid', help='Thresholds of the training sweep for the archetype groups: MIN MAX N, N evenly spaced values in [MIN, MAX] (e.g. 0.05 0.95 19) [0.3 0.7 15]', nargs=3, type=float, default=None, metavar=('MIN', 'MAX', 'N'))
    eval_group.add_argument('--archetype-criterion', help='How the archetype threshold is chosen on the training sweep {logrank|hr-ci-low}: smallest log-rank p or largest lower bound of the 95%% CI of the HR high vs low [logrank]', choices=['logrank', 'hr-ci-low'], default='logrank', metavar='str')

    transform_group = parser_nsurv.add_argument_group('Transformation parameters')
    transform_group.add_argument('--robust-parameter', help='Quantile range for robust scaler', type=parse_robust_parameter, metavar='VAL1,VAL2', default=[25.0, 75.0])
    transform_group.add_argument('--n-quantiles', help='Number of quantiles for Quantile Transformation', type=int, default=100)

    other_group = parser_nsurv.add_argument_group('Other arguments')
    other_group.add_argument('--seed', help='Seed for cross-validation, stochastic algorithms and bootstrap [None]', metavar="int", type=int, default=None)
    other_group.add_argument('-t', '--threads', help='Number of threads [1]', type=int, default=1, metavar='int')
    other_group.add_argument('-v', '--verbose', help='Enable scikit-learn/scikit-survival Warnings messages [False]', action='store_true')

    parser_nsurv.set_defaults(func=run_subtool)

    ## PILOT_SURV ##

    parser_psurv = subparsers.add_parser('PILOT_SURV', help='Leakage-safe survival analysis of one fully pre-specified pipeline (transformation + feature selection + survival model), hyperparameters tuned by the inner CV, the test set used once')

    required = parser_psurv.add_argument_group('Required I/O arguments')

    required.add_argument('-i', '--input', help='TSV file containing pyradiomics feature-extracted data for the training set (ptid column)', metavar='TSV', required=True)
    required.add_argument('-m', '--metadata', help='TSV file (ptid column) containing survival time and event of the training set', metavar='TSV', required=True)
    required.add_argument('--validation', help='TSV file containing pyradiomics feature-extracted data for the test set. Used exactly once, at the end, never for any selection decision', metavar='TSV', required=True)
    required.add_argument('-mv', '--metadata-validation', help='TSV file (ptid column) containing survival time and event of the test set', metavar='TSV', required=True)
    required.add_argument('-o', '--output', help='Output folder', metavar='DIR', required=True)
    required.add_argument('-j', '--json', help='JSON file with the survival model hyperparameter grids (keys parameters_RF, parameters_GB, parameters_CWGB, parameters_SSVM, optional parameters_CoxPH; see parameters.SURV.json)', metavar='JSON', required=True)

    outcome_group = parser_psurv.add_argument_group('Outcome columns')
    outcome_group.add_argument('--time-col', help='Survival time column in -m/-mv [OS.time]', default='OS.time', metavar='str')
    outcome_group.add_argument('--event-col', help='Event column in -m/-mv, 0 = censored, anything else = event [OS.status]', default='OS.status', metavar='str')

    additionals = parser_psurv.add_argument_group('Additional arguments')
    additionals.add_argument('--additional', help='TSV containing additional covariates for the training set, merged with the features', metavar='TSV')
    additionals.add_argument('--additional-validation', help='TSV containing additional covariates for the test set, merged with the features', metavar='TSV')

    clinical_group = parser_psurv.add_argument_group('Clinical reference model (optional)')
    clinical_group.add_argument('--clinical', help='TSV (ptid column) with the clinical covariates of the training set (it can be the -m file itself)', metavar='TSV')
    clinical_group.add_argument('--clinical-validation', help='TSV (ptid column) with the clinical covariates of the test set (required with --clinical)', metavar='TSV')
    clinical_group.add_argument('--clinical-columns', help='Clinical covariates of the clinical Cox model, listed explicitly (required with --clinical)', nargs='+', default=None, metavar='str')
    clinical_group.add_argument('--clinical-ridge', help='Ridge penalty of the clinical Cox models [1e-4]', type=float, default=1e-4, metavar='float')

    # NOTE: choices kept in sync with NESTOR_SURV above / PYRAMID._engine.surv_engine.
    pipe_group = parser_psurv.add_argument_group('Pre-specified pipeline (single choice per axis)')
    pipe_group.add_argument('--transformation', help='Transformation to apply [none]',
                             choices=['none', 'scaler', 'normalize', 'mixture', 'robust', 'yeo-johnson', 'box-cox', 'quantile-uniform', 'quantile-normal'],
                             default='none', metavar='str')
    pipe_group.add_argument('--fs-algorithm', help='Feature selection to apply: none, vif, univariate, lasso, elasticnet [lasso]',
                             choices=['none', 'vif', 'univariate', 'lasso', 'elasticnet'], default='lasso', metavar='str')
    pipe_group.add_argument('--model', help='Survival model {CoxPH|RSF|GBS|CWGB|SSVM}; its hyperparameters are tuned by the inner CV', choices=['CoxPH', 'RSF', 'GBS', 'CWGB', 'SSVM'], required=True, metavar='str')
    pipe_group.add_argument('--fs-n-features-grid', help='Candidate feature counts searched by the inner CV for univariate [5 10 20 30]', nargs='+', type=int, default=[5, 10, 20, 30], metavar='int')
    pipe_group.add_argument('--fs-alpha-grid', help='Candidate penalties for lasso/elasticnet, as fractions of the alpha_max of the data being fitted [0.5 0.2 0.1 0.05 0.02]', nargs='+', type=float, default=[0.5, 0.2, 0.1, 0.05, 0.02], metavar='float')
    pipe_group.add_argument('--vif-threshold', help='VIF threshold of the vif selector [5]', type=float, default=5.0, metavar='float')

    search_group = parser_psurv.add_argument_group('Inner cross-validation (training set only, used to tune the model)')
    search_group.add_argument('--inner-n-splits', help='Number of inner folds, stratified on the event [3]', type=int, default=3, metavar='int')
    search_group.add_argument('--inner-n-repeats', help='Number of inner repetitions [3]', type=int, default=3, metavar='int')
    search_group.add_argument('-s', '--search', help='Whether to tune with Grid or Randomized search CV {GridSearchCV|RandomizedSearchCV} [RandomizedSearchCV]', choices=['GridSearchCV', 'RandomizedSearchCV'], default='RandomizedSearchCV', metavar='str')
    search_group.add_argument('--n-iter', help='Number of parameter settings sampled when --search is RandomizedSearchCV [5]', type=int, default=5, metavar='int')

    eval_group = parser_psurv.add_argument_group('Evaluation on the test set')
    eval_group.add_argument('--time-points', help='Times of the time-dependent AUC, in the units of --time-col (e.g. 2 5) [25th/50th/75th percentile of training event times]', nargs='+', type=float, default=None, metavar='float')
    eval_group.add_argument('--tau', help='Truncation time of Uno c-index [90th percentile of training follow-up]', type=float, default=None, metavar='float')
    eval_group.add_argument('--n-bootstrap', help='Patient-level bootstrap resamples of the test set for the 95%% CI [2000]', type=int, default=2000, metavar='int')
    eval_group.add_argument('--archetypes', help='Archetype risk groups (archetypes of the OOF training risk quartiles, threshold chosen by a sweep on the training set) [False]', action='store_true')
    eval_group.add_argument('--archetype-grid', help='Thresholds of the training sweep for the archetype groups: MIN MAX N, N evenly spaced values in [MIN, MAX] (e.g. 0.05 0.95 19) [0.3 0.7 15]', nargs=3, type=float, default=None, metavar=('MIN', 'MAX', 'N'))
    eval_group.add_argument('--archetype-criterion', help='How the archetype threshold is chosen on the training sweep {logrank|hr-ci-low}: smallest log-rank p or largest lower bound of the 95%% CI of the HR high vs low [logrank]', choices=['logrank', 'hr-ci-low'], default='logrank', metavar='str')

    transform_group = parser_psurv.add_argument_group('Transformation parameters')
    transform_group.add_argument('--robust-parameter', help='Quantile range for robust scaler', type=parse_robust_parameter, metavar='VAL1,VAL2', default=[25.0, 75.0])
    transform_group.add_argument('--n-quantiles', help='Number of quantiles for Quantile Transformation', type=int, default=100)

    other_group = parser_psurv.add_argument_group('Other arguments')
    other_group.add_argument('--seed', help='Seed for cross-validation, stochastic algorithms and bootstrap [None]', metavar="int", type=int, default=None)
    other_group.add_argument('-t', '--threads', help='Number of threads [1]', type=int, default=1, metavar='int')
    other_group.add_argument('-v', '--verbose', help='Enable scikit-learn/scikit-survival Warnings messages [False]', action='store_true')

    parser_psurv.set_defaults(func=run_subtool)

    ## PILOT ##


    parser_pilot = subparsers.add_parser('PILOT', help='Leakage-safe nested cross-validation of a single, fully pre-specified radiomics pipeline (transformation + sampler + feature selection + classifier), hyperparameters tuned by the inner CV')

    required = parser_pilot.add_argument_group('Required I/O arguments')

    required.add_argument('-i', '--input', help='TSV file containing pyradiomics feature-extracted data for the whole dataset', metavar='TSV', required=True)
    required.add_argument('-m', '--metadata', help='TSV file containing the label to be predicted', metavar='TSV', required=True)
    required.add_argument('-l', '--label', help='Label to be predicted', metavar='str', required=True)
    required.add_argument('-o', '--output', help='Output folder', metavar='DIR', required=True)
    required.add_argument('-j', '--json', help='JSON file with Machine Learning algorithm hyperparameter grids', metavar='JSON', required=True)

    additionals = parser_pilot.add_argument_group('Additional arguments')
    additionals.add_argument('--additional', help='TSV containing additional covariates', metavar='TSV')

    validation_group = parser_pilot.add_argument_group('Fixed external validation (optional)')
    validation_group.add_argument('--validation', help='TSV file containing pyradiomics feature-extracted data for a fixed, independent validation set. If given, the entire nested search (candidate generation, inner CV ranking, selection) runs within -i/--input alone, and this set is used exactly once, at the end, for a single held-out evaluation - it is never involved in any selection decision. --outer-n-splits/--outer-n-repeats are ignored when this is set.', metavar='TSV')
    validation_group.add_argument('-mv', '--metadata-validation', help='TSV file containing the label for the validation set (required if --validation is given)', metavar='TSV')
    validation_group.add_argument('--additional-validation', help='TSV containing additional covariates for the validation set', metavar='TSV')

    outer_group = parser_pilot.add_argument_group('Outer cross-validation')
    outer_group.add_argument('--outer-n-splits', help='Number of outer folds [5]', type=int, default=5, metavar='int')
    outer_group.add_argument('--outer-n-repeats', help='Number of outer repetitions [5]', type=int, default=5, metavar='int')

    inner_group = parser_pilot.add_argument_group('Inner cross-validation (used to tune the classifier)')
    inner_group.add_argument('--inner-n-splits', help='Number of inner folds [3]', type=int, default=3, metavar='int')
    inner_group.add_argument('--inner-n-repeats', help='Number of inner repetitions [1]', type=int, default=1, metavar='int')

    pipe_group = parser_pilot.add_argument_group('Pre-specified pipeline (single choice per axis)')
    pipe_group.add_argument('--transformation', help='Transformation to apply [none]',
                             choices=['none', 'scaler', 'normalize', 'mixture', 'robust', 'yeo-johnson', 'box-cox', 'quantile-uniform', 'quantile-normal'],
                             default='none', metavar='str')
    pipe_group.add_argument('--sampler', help='Sampling algorithm to apply [none]',
                             choices=['none', 'SMOTE', 'ADASYN', 'SMOTETomek', 'SMOTEEN', 'AllKNN', 'CNN', 'RENN'],
                             default='none', metavar='str')
    pipe_group.add_argument('--fs-algorithm', help='Feature selection algorithm to apply, or "consensus" [ANOVA]',
                             choices=['ANOVA', 'MI', 'RFECV_LR', 'RFECV_LR_L1', 'RFECV_LR_L2', 'RFECV_LR_EN', 'RFECV_Perceptron', 'RFECV_RF', 'RFECV_GB', 'RFECV_SVM', 'Lasso', 'ElasticNet', 'Agglomerative', 'consensus'],
                             default='ANOVA', metavar='str')
    pipe_group.add_argument('--classifier', help='Classifier; its hyperparameter grid is read from the parameters_<classifier> entry of -j/--json (other entries are ignored)',
                             choices=['RandomForestClassifier', 'LogisticRegression_l2', 'LogisticRegression_elasticnet', 'LogisticRegression_l1', 'SupportVectorMachine_linear', 'SupportVectorMachine_rbf', 'SupportVectorMachine_sigmoid', 'SupportVectorMachine_mixed', 'GaussianNB', 'KNeighborsClassifier', 'DecisionTreeClassifier', 'Perceptron_l1', 'Perceptron_l2', 'Perceptron_elasticnet', 'GradientBoost'],
                             required=True, metavar='str')
    pipe_group.add_argument('--fs-consensus-algorithms', help='Algorithms combined into the consensus (required if --fs-algorithm consensus)', nargs='+',
                             choices=['ANOVA', 'MI', 'RFECV_LR', 'RFECV_LR_L1', 'RFECV_LR_L2', 'RFECV_LR_EN', 'RFECV_Perceptron', 'RFECV_RF', 'RFECV_GB', 'RFECV_SVM', 'Lasso', 'ElasticNet', 'Agglomerative'],
                             default=None, metavar='str')
    pipe_group.add_argument('--fs-consensus-min-support', help='Minimum number of algorithms that must agree on a feature when --fs-algorithm is consensus [strict majority of the algorithms that did not fail on the fold]', type=int, default=None, metavar='int')
    pipe_group.add_argument('--fs-n-features-grid', help='Candidate feature counts searched by the inner CV for ANOVA/MI (and for their votes inside the consensus). A count at least as large as the number of features keeps them all [5 10 20 50]', nargs='+', type=int, default=[5, 10, 20, 50], metavar='int')
    pipe_group.add_argument('--fs-C-grid', help='Candidate regularization strengths searched by the inner CV for Lasso/ElasticNet [default: 50-point log-spaced sweep, 1e-5 to 1e5, same as the original FS.GridReg]', nargs='+', type=float, default=None, metavar='float')
    pipe_group.add_argument('--fs-features-per-cluster', help='Features kept per cluster for Agglomerative [5]', type=int, default=5, metavar='int')
    pipe_group.add_argument('-s', '--search', help='Whether to tune with Grid or Randomized search CV {GridSearchCV|RandomizedSearchCV} [RandomizedSearchCV]', choices=['GridSearchCV', 'RandomizedSearchCV'], default='RandomizedSearchCV', metavar='str')
    pipe_group.add_argument('--metric', help='Inner-CV metric used to tune the hyperparameters and to score the RFECV feature selectors {f1|precision|recall|roc_auc|average_precision|balanced_accuracy} [f1]', choices=['f1', 'precision', 'recall', 'roc_auc', 'average_precision', 'balanced_accuracy'], default='f1', metavar='str')
    pipe_group.add_argument('--n-iter', help='Number of parameter settings sampled when --search is RandomizedSearchCV [20]', type=int, default=20, metavar='int')
    pipe_group.add_argument('--n-bootstrap', help='Patient-level bootstrap resamples for the final clinical-metrics 95%% CI (clinical_metrics_summary.tsv) [2000]', type=int, default=2000, metavar='int')
    pipe_group.add_argument('--threshold-selection', help='How to pick the classification threshold {fixed|prevalence|youden|clinical-cost} [fixed]. All four use ONLY the outer-training set, never the outer-test/validation set. fixed = 0.5 always. prevalence = the training set\'s positive-class proportion. youden = the point on the ROC curve (in-sample on the training set) maximising sensitivity+specificity-1. clinical-cost = 1/(1+cost_ratio), a declared-not-fit cutoff from --fn-fp-cost-ratio.', choices=['fixed', 'prevalence', 'youden', 'clinical-cost'], default='fixed', metavar='str')
    pipe_group.add_argument('--fn-fp-cost-ratio', help='Only used when --threshold-selection clinical-cost: how many times costlier a false negative is than a false positive [1.0] (1.0 reduces to the same threshold as fixed, 0.5).', type=float, default=1.0, metavar='float')
    pipe_group.add_argument('--calibrate-probabilities', help='Recalibrate the predicted probabilities (Platt-style, fit on the outer-training set only) before applying --threshold-selection. Off by default.', action='store_true')

    sampling_group = parser_pilot.add_argument_group('Sampling parameters')
    sampling_group.add_argument('--sampling-strategy', help='Sampling percentage to resample the minority class [auto]', metavar="float|str", type=str, choices=[*map(lambda x: str(round(x * 0.1, 1)), range(0, 11))] + ['auto'] + ['all'], default='auto')
    sampling_group.add_argument('--neighbors', help='n neighbors to be used for sampling strategy [5]', metavar="int", type=int, default=5)

    transform_group = parser_pilot.add_argument_group('Transformation parameters')
    transform_group.add_argument('--robust-parameter', help='Quantile range for robust scaler', type=parse_robust_parameter, metavar='VAL1,VAL2', default=[25.0, 75.0])
    transform_group.add_argument('--n-quantiles', help='Number of quantiles for Quantile Transformation', type=int, default=100)

    other_group = parser_pilot.add_argument_group('Other arguments')
    other_group.add_argument('--seed', help='Seed for cross-validation and stochastic algorithms [None]', metavar="int", type=int, default=None)
    other_group.add_argument('-t', '--threads', help='Number of threads [1]', type=int, default=1, metavar='int')
    other_group.add_argument('-v', '--verbose', help='Enable scikit-learn Warnings messages [False]', action='store_true')

    expensive_group = parser_pilot.add_argument_group('Optional, expensive outputs (off by default)')
    expensive_group.add_argument('--save-models', help='Persist the selected pipeline to disk (.sav, via joblib) for every outer fold [False]', action='store_true')
    expensive_group.add_argument('--full-fs-sweep', help='If --fs-algorithm consensus, additionally rerun on each outer fold\'s training data the standalone FS analysis of the consensus algorithms: the ranking and plots of every algorithm (FS.AlgorithmMapper) and the rank-threshold sweep that cross-validates the feature subsets which at least N algorithms rank within their top K (FS.FindNfeatures, with the rank threshold fixed at 20, the default of FS --rank). Descriptive only: it does not affect the reported metrics, and its cross-validation scores are optimistic because features are ranked on the same data. Very expensive [False]', action='store_true')

    parser_pilot.set_defaults(func=run_subtool)

    ## VIEWER ##

    parser_viewer = subparsers.add_parser('VIEWER', help='Interactive explorer of NESTOR results (Streamlit): build a bundle from NESTOR outputs with --export, then open it in the browser')
    viewer_group = parser_viewer.add_argument_group('Arguments')
    viewer_group.add_argument('-i', '--input', help='Bundle folder to open; with --export, one NESTOR output folder (use with --task)', nargs='+', metavar='DIR')
    viewer_group.add_argument('--export', help='Build a bundle (aggregate metrics and curves, no predicted probabilities or patient identifiers) from NESTOR outputs run with --validation [False]', action='store_true')
    viewer_group.add_argument('--battery', help='With --export: TSV with columns task and outdir (one NESTOR output folder per task)', metavar='TSV')
    viewer_group.add_argument('--override', help='With --battery: TASK=DIR replacing the folder of TASK (repeatable)', action='append', metavar='TASK=DIR')
    viewer_group.add_argument('--task', help='With --export -i <folder>: name of the task', metavar='str')
    viewer_group.add_argument('--add', help='With --export: TASK=DIR adding one more task, a NESTOR or NESTOR_SURV output folder (repeatable)', action='append', metavar='TASK=DIR')
    viewer_group.add_argument('--clinical-run', help='With --export, for a NESTOR_SURV task: TASK=DIR, the NESTOR_SURV run of the same search with the clinical reference model (--clinical); its clinical and clinical + radiomic models are added (repeatable)', action='append', metavar='TASK=DIR')
    viewer_group.add_argument('--tau', help='With --export, for NESTOR_SURV tasks: truncation time of Uno C-index used in the run [recovered from the run]', type=float, metavar='float')
    viewer_group.add_argument('-o', '--output', help='With --export: bundle folder to write', metavar='DIR')
    viewer_group.add_argument('-j', '--json', help='With --export: hyperparameter JSON of the run (parameters.json), shown as the grids explored', metavar='JSON')
    viewer_group.add_argument('--port', help='Port of the local explorer [8501]', type=int, default=8501, metavar='int')
    parser_viewer.set_defaults(func=run_subtool)

    ## ENSEMBLE ##


    parser_ensemble = subparsers.add_parser('ENSEMBLE', help='Ensemble of the top performing workflows by averaging their posterior probabilities')

    required = parser_ensemble.add_argument_group('Required I/O arguments')

    required.add_argument('-i', '--input', help='TSV file with the models to combine: an ensemble_export.*.tsv written by NESTOR, PILOT or PREDICT (needs the prob column; inner_score and ptid are used when present)', metavar='TSV', required=True)
    required.add_argument('-o', '--output', help='Output folder', metavar='DIR', required=True)
    required.add_argument('-mv', '--metadata-validation', '--metadata_validation', dest='metadata_validation', help='TSV file indexed by ptid containing the label of the validation set', metavar='TSV', required=True)
    required.add_argument('-l', '--label', help='Label to be predicted', metavar='str', required=True)
    required.add_argument('-v', '--validation', help='TSV file contained transformed feature-extracted for test dataset', metavar='TSV', required=True)
    weighting_group = parser_ensemble.add_argument_group('Ensemble weighting')
    weighting_group.add_argument('--ensemble-weighting', help='How to combine the selected models\' probabilities {uniform|linear|softmax} [uniform]. uniform = plain average (unchanged default behaviour). linear = weight proportional to inner_score. softmax = weight proportional to exp(inner_score / --ensemble-temperature), sharper than linear. Exploratory - not the default reported methodology; compare against uniform before treating results as final.', choices=['uniform', 'linear', 'softmax'], default='uniform', metavar='str')
    weighting_group.add_argument('--ensemble-temperature', help='Temperature for --ensemble-weighting softmax (ignored otherwise) [1.0]. Lower = more aggressive weighting toward the highest inner_score model(s); higher = closer to uniform.', type=float, default=1.0, metavar='float')

    parser_ensemble.set_defaults(func=run_subtool)


    ## SLIC ##


    parser_slic = subparsers.add_parser('SLIC', help='Standalone class-imbalance resampling (SMOTE/ADASYN/SMOTETomek/SMOTEEN/AllKNN/CNN/RENN) on a feature+label TSV')

    required = parser_slic.add_argument_group('Required I/O arguments')

    required.add_argument('-i', '--input', help='TSV file containing pyradiomics feature-extracted data, or an already-transformed feature TSV (e.g. DaTrax output) - both are ptid-indexed numeric feature tables and are read identically', metavar='TSV', required=True)
    required.add_argument('-m', '--metadata', help='TSV file containing the label to be predicted', metavar='TSV', required=True)
    required.add_argument('-l', '--label', help='Label to be predicted', metavar='str', required=True)
    required.add_argument('-o', '--output', help='Output folder', metavar='DIR', required=True)
    required.add_argument('-a', '--algorithm', help='Resampling algorithm to apply', choices=['SMOTE', 'SMOTETomek', 'SMOTEEN', 'AllKNN', 'CNN', 'RENN', 'ADASYN'], required=True, metavar='str')

    additionals = parser_slic.add_argument_group('Additional arguments')
    additionals.add_argument('--additional', help='TSV containing additional covariates', metavar='TSV')

    # NOTE: same discrete grid as NESTOR's --sampling-strategy (kept in sync intentionally).
    sampling_group = parser_slic.add_argument_group('Sampling parameters')
    sampling_group.add_argument('--sampling-strategy', help='Sampling percentage to resample the minority class [auto]', metavar="float|str", type=str, choices=[*map(lambda x: str(round(x * 0.1, 1)), range(0, 11))] + ['auto'] + ['all'], default='auto')
    sampling_group.add_argument('--neighbors', help='n neighbors to be used for sampling strategy [5]', metavar="int", type=int, default=5)

    other_group = parser_slic.add_argument_group('Other arguments')
    other_group.add_argument('--seed', help='Seed for stochastic resampling algorithms [None]', metavar="int", type=int, default=None)
    other_group.add_argument('-t', '--threads', help='Number of threads [1]', type=int, default=1, metavar='int')

    parser_slic.set_defaults(func=run_subtool)


    ## DaTrax ##


    parser_datrax = subparsers.add_parser('DaTrax', help='Standalone data transformation/scaling (scaler/normalize/mixture/robust/yeo-johnson/box-cox/quantile-uniform/quantile-normal) on a feature TSV, with optional matched transform of a validation set')

    required = parser_datrax.add_argument_group('Required I/O arguments')

    required.add_argument('-i', '--input', help='TSV file containing pyradiomics feature-extracted data for the training set', metavar='TSV', required=True)
    required.add_argument('-o', '--output', help='Output folder', metavar='DIR', required=True)
    required.add_argument('--transformation', help='Transformation to apply', choices=['scaler', 'normalize', 'mixture', 'robust', 'yeo-johnson', 'box-cox', 'quantile-uniform', 'quantile-normal'], required=True, metavar='str')

    validation_group = parser_datrax.add_argument_group('Optional matched validation set')
    validation_group.add_argument('--validation', help='TSV file containing pyradiomics feature-extracted data for a validation/test set, transformed using statistics fit on the training set only (no leakage)', metavar='TSV')
    validation_group.add_argument('--additional-validation', help='TSV containing additional covariates for the validation set', metavar='TSV')

    additionals = parser_datrax.add_argument_group('Additional arguments')
    additionals.add_argument('--additional-training', help='TSV containing additional covariates for training', metavar='TSV')

    transform_group = parser_datrax.add_argument_group('Transformation parameters')
    transform_group.add_argument('--robust-parameter', help='Quantile range for robust scaler [25.0,75.0]', type=parse_robust_parameter, metavar='VAL1,VAL2', default=[25.0, 75.0])
    transform_group.add_argument('--n-quantiles', help='Number of quantiles for Quantile Transformation [100]', type=int, default=100)

    other_group = parser_datrax.add_argument_group('Other arguments')
    other_group.add_argument('--seed', help='Seed for the noise of the Yeo-Johnson / Box-Cox fallback, used only when the power transform fails on a (near-)constant or extreme column [None]', metavar="int", type=int, default=None)

    parser_datrax.set_defaults(func=run_subtool)


    ## FS ##


    parser_fs = subparsers.add_parser('FS', help='Standalone flat-CV feature-selection benchmark: evaluate one or more FS algorithms (optionally their consensus) against a fixed set of 12 classifiers')

    required = parser_fs.add_argument_group('Required I/O arguments')

    required.add_argument('-i', '--input', help='TSV file containing pyradiomics feature-extracted data', metavar='TSV', required=True)
    required.add_argument('-o', '--output', help='Output folder', metavar='DIR', required=True)
    required.add_argument('-l', '--label', help='Label to be predicted', metavar='str', required=True)
    required.add_argument('--fs-algorithms', dest='algorithms', help='Feature selection algorithm(s) to evaluate', nargs='+', choices=['ANOVA', 'MI', 'RFECV_LR', 'RFECV_LR_L1', 'RFECV_LR_L2', 'RFECV_LR_EN', 'RFECV_Perceptron', 'RFECV_RF', 'RFECV_GB', 'RFECV_SVM', 'Lasso', 'ElasticNet', 'Agglomerative'], required=True, metavar='str')

    additionals = parser_fs.add_argument_group('Additional arguments')
    additionals.add_argument('-m', '--metadata', help='TSV file containing the label to be predicted, if not already a column of --input', metavar='TSV')
    additionals.add_argument('--additional', help='TSV containing additional covariates', metavar='TSV')

    consensus_group = parser_fs.add_argument_group('Consensus parameters (used only with --fs-consensus)')
    consensus_group.add_argument('--fs-consensus', dest='consensus', help='Additionally find the optimal feature subset via consensus across --fs-algorithms (at least 2 required) [False]', action='store_true')
    consensus_group.add_argument('--n-max-allowed-features', help='Maximum number of features allowed in a selected subset [20]', type=int, default=20, metavar='int')
    consensus_group.add_argument('--rank', help='Maximum rank position considered when building candidate subsets [20]', type=int, default=20, metavar='int')
    consensus_group.add_argument('--supporting-algorithm', help='Minimum number of algorithms that must support a feature [3]', type=int, default=3, metavar='int')
    consensus_group.add_argument('--threshold', help='Minimum cross-validated score (absolute value of --metric, not a fraction of the best score) that at least 3 of the 12 classifiers must reach for a rank threshold to be retained [0.6]', type=float, default=0.6, metavar='float')

    cv_group = parser_fs.add_argument_group('Evaluation parameters')
    cv_group.add_argument('--metric', help='Metric used to rank algorithms/classifiers {f1|precision|recall|roc_auc|average_precision|balanced_accuracy} [f1]', choices=['f1', 'precision', 'recall', 'roc_auc', 'average_precision', 'balanced_accuracy'], default='f1', metavar='str')
    cv_group.add_argument('--n-splits', help='Number of CV folds [5]', type=int, default=5, metavar='int')
    cv_group.add_argument('--n-repeats', help='Number of CV repeats [5]', type=int, default=5, metavar='int')

    other_group = parser_fs.add_argument_group('Other arguments')
    other_group.add_argument('--seed', help='Seed for reproducibility [None]', metavar="int", type=int, default=None)
    other_group.add_argument('-t', '--threads', help='Number of threads [1]', type=int, default=1, metavar='int')
    other_group.add_argument('--verbose', help='Enable scikit-learn warnings [False]', action='store_true')

    parser_fs.set_defaults(func=run_subtool)


    ## HyPerTune ##


    parser_hypertune = subparsers.add_parser('HyPerTune', help='Standalone hyperparameter tuning (Grid or Randomized search CV) of the classifiers in a JSON file, repeated for each feature subset of a feature-selection table (as written by FS)')

    required = parser_hypertune.add_argument_group('Required I/O arguments')

    required.add_argument('-i', '--input', help='TSV file with the training features; it must also contain the label column unless --metadata is given (e.g. train.sampled.filtered.tsv written by FS). With --metadata or --additional it must have a ptid column', metavar='TSV', required=True)
    required.add_argument('-l', '--label', help='Label to be predicted', metavar='str', required=True)
    required.add_argument('-o', '--output', help='Output folder', metavar='DIR', required=True)
    required.add_argument('-j', '--json', help='JSON file with Machine Learning algorithm hyperparameter grids', metavar='JSON', required=True)
    required.add_argument('--feature-selection', help='TSV feature-selection table: features as rows, one column per algorithm, NA where the feature is not selected (e.g. FS.results.tsv written by FS)', metavar='TSV', required=True)

    additionals = parser_hypertune.add_argument_group('Additional arguments')
    additionals.add_argument('-m', '--metadata', help='TSV file indexed by ptid containing the label to be predicted, if not already a column of --input', metavar='TSV')
    additionals.add_argument('--additional', help='TSV file indexed by ptid containing additional covariates, merged with the features of --input', metavar='TSV')

    search_group = parser_hypertune.add_argument_group('Search parameters')
    search_group.add_argument('-s', '--search', help='Whether to tune with Grid or Randomized search CV {GridSearchCV|RandomizedSearchCV} [RandomizedSearchCV]', choices=['GridSearchCV', 'RandomizedSearchCV'], default='RandomizedSearchCV', metavar='str')
    search_group.add_argument('--metric', help='Metric used to score the search {f1|precision|recall|roc_auc|average_precision|balanced_accuracy} [f1]', choices=['f1', 'precision', 'recall', 'roc_auc', 'average_precision', 'balanced_accuracy'], default='f1', metavar='str')
    search_group.add_argument('--threshold', help='Minimum best CV score for a tuned model to be saved; models below it are only listed in discarded_results_*.tsv [0.6]', type=float, default=0.6, metavar='float')
    search_group.add_argument('--n-splits', help='Number of CV folds used for tuning [3]', type=int, default=3, metavar='int')
    search_group.add_argument('--n-repeats', help='Number of CV repetitions used for tuning [1]', type=int, default=1, metavar='int')

    other_group = parser_hypertune.add_argument_group('Other arguments')
    other_group.add_argument('--seed', help='Seed for reproducibility [None]', metavar="int", type=int, default=None)
    other_group.add_argument('-t', '--threads', help='Number of threads [1]', type=int, default=1, metavar='int')
    other_group.add_argument('--verbose', help='Enable scikit-learn warnings [False]', action='store_true')

    parser_hypertune.set_defaults(func=run_subtool)


    ## PREDICT ##


    parser_predict = subparsers.add_parser('PREDICT', help='Standalone evaluation, on an independent validation set, of the models tuned by HyPerTune (one .sav per classifier and feature subset): classification metrics, ROC/PR/confusion-matrix plots and, optionally, a permutation test')

    required = parser_predict.add_argument_group('Required I/O arguments')

    required.add_argument('-i', '--input', help='TSV file with the training features, as given to HyPerTune; it must also contain the label column unless --metadata-training is given (e.g. train.sampled.filtered.tsv written by FS)', metavar='TSV', required=True)
    required.add_argument('--validation', help='TSV file with the validation features, indexed by ptid', metavar='TSV', required=True)
    required.add_argument('-mv', '--metadata-validation', help='TSV file indexed by ptid containing the label of the validation set', metavar='TSV', required=True)
    required.add_argument('-l', '--label', help='Label to be predicted', metavar='str', required=True)
    required.add_argument('--feature-selection', help='TSV feature-selection table the models were tuned with: features as rows, one column per algorithm, NA where the feature is not selected (e.g. FS.results.tsv written by FS)', metavar='TSV', required=True)
    required.add_argument('-d', '--dir', help='Folder with the .sav models written by HyPerTune', metavar='DIR', required=True)
    required.add_argument('-o', '--output', help='Output folder', metavar='DIR', required=True)

    additionals = parser_predict.add_argument_group('Additional arguments')
    additionals.add_argument('-m', '--metadata-training', help='TSV file indexed by ptid containing the label of the training set, if not already a column of --input', metavar='TSV')
    additionals.add_argument('--additional-training', help='TSV file indexed by ptid containing additional covariates for the training set', metavar='TSV')
    additionals.add_argument('--additional-validation', help='TSV file indexed by ptid containing additional covariates for the validation set', metavar='TSV')

    permutation_group = parser_predict.add_argument_group('Permutation test')
    permutation_group.add_argument('--permutation', help='Also run a permutation test (F1) for every model [False]', action='store_true')
    permutation_group.add_argument('--n-perm', help='Number of permutations [100]', type=int, default=100, metavar='int')

    cv_group = parser_predict.add_argument_group('Calibration parameters')
    cv_group.add_argument('--n-splits', help='Number of CV folds used only to calibrate the probabilities of models without predict_proba (e.g. Perceptron) [3]', type=int, default=3, metavar='int')
    cv_group.add_argument('--n-repeats', help='Number of CV repetitions used only to calibrate the probabilities of models without predict_proba [1]', type=int, default=1, metavar='int')

    other_group = parser_predict.add_argument_group('Other arguments')
    other_group.add_argument('--seed', help='Seed for reproducibility [None]', metavar="int", type=int, default=None)
    other_group.add_argument('--verbose', help='Enable scikit-learn warnings [False]', action='store_true')

    export_group = parser_predict.add_argument_group('Input for ENSEMBLE')
    export_group.add_argument('--selection-criteria', help='Write one ensemble_export.<criterion>.tsv per criterion, with the best k models ranked by their HyPerTune CV score (never by performance on the validation set); pass the flag with no value to write none {top1|top5|top10} [top1 top5 top10]', nargs='*', choices=['top1', 'top5', 'top10'], default=['top1', 'top5', 'top10'], metavar='str')
    export_group.add_argument('--transformation', help='Name of the transformation applied upstream (DaTrax), written in the ensemble_export only to name the pipelines [unknown]', default='unknown', metavar='str')
    export_group.add_argument('--sampling', help='Name of the sampler applied upstream (SLIC), written in the ensemble_export only to name the pipelines [unknown]', default='unknown', metavar='str')

    parser_predict.set_defaults(func=run_subtool)


    #print help if no subcommand nor --help provided

    if len(sys.argv)==1:

        print(fr"""     
    
    ██████╗ ██╗   ██╗██████╗  █████╗ ███╗   ███╗██╗██████╗ 
    ██╔══██╗╚██╗ ██╔╝██╔══██╗██╔══██╗████╗ ████║██║██╔══██╗
    ██████╔╝ ╚████╔╝ ██████╔╝███████║██╔████╔██║██║██║  ██║
    ██╔═══╝   ╚██╔╝  ██╔══██╗██╔══██║██║╚██╔╝██║██║██║  ██║
    ██║        ██║   ██║  ██║██║  ██║██║ ╚═╝ ██║██║██████╔╝
    ╚═╝        ╚═╝   ╚═╝  ╚═╝╚═╝  ╚═╝╚═╝     ╚═╝╚═╝╚═════╝  v{__version__}                                                          
    
    """)
        
        parser.print_help(sys.stderr)
        sys.exit(1)

    #case-insensitive submodules
    
    if sys.argv[1].lower() == 'nestor':

        sys.argv[1] = 'NESTOR'

    elif sys.argv[1].lower() in ('nestor_surv', 'nestor-surv'):

        sys.argv[1] = 'NESTOR_SURV'

    elif sys.argv[1].lower() in ('pilot_surv', 'pilot-surv'):

        sys.argv[1] = 'PILOT_SURV'

    elif sys.argv[1].lower() == 'pilot':

        sys.argv[1] = 'PILOT'

    elif sys.argv[1].lower() == 'viewer':

        sys.argv[1] = 'VIEWER'

    elif sys.argv[1].lower() == 'ensemble':

        sys.argv[1] = 'ENSEMBLE'

    elif sys.argv[1].lower() == 'slic':

        sys.argv[1] = 'SLIC'

    elif sys.argv[1].lower() == 'datrax':

        sys.argv[1] = 'DaTrax'

    elif sys.argv[1].lower() == 'fs':

        sys.argv[1] = 'FS'

    elif sys.argv[1].lower() == 'hypertune':

        sys.argv[1] = 'HyPerTune'

    elif sys.argv[1].lower() == 'predict':

        sys.argv[1] = 'PREDICT'
    
    args = parser.parse_args()
    args.func(parser, args)


def parse_robust_parameter(value):

    '''
    Parse command line when Robust transform is setted
    '''

    try:
        return [float(x) for x in value.split(',')]
    
    except ValueError:
        
        raise argparse.ArgumentTypeError("The --robust-parameter argument must contain two numeric values separated by a comma.")


def run_subtool(parser, args):


    if args.command == 'NESTOR':

        from .NESTOR import NESTOR as submodule

        if args.validation and not args.metadata_validation:

            parser.error("-mv/--metadata-validation is required when --validation is given.")

    elif args.command == 'NESTOR_SURV':

        from .NESTOR_SURV import NESTOR_SURV as submodule

        if args.clinical and not (args.clinical_validation and args.clinical_columns):

            parser.error("--clinical requires --clinical-validation and --clinical-columns.")

    elif args.command == 'PILOT_SURV':

        from .PILOT_SURV import PILOT_SURV as submodule

        if args.clinical and not (args.clinical_validation and args.clinical_columns):

            parser.error("--clinical requires --clinical-validation and --clinical-columns.")

    elif args.command == 'PILOT':

        from .PILOT import PILOT as submodule

        if args.fs_algorithm == 'consensus' and (not args.fs_consensus_algorithms or len(args.fs_consensus_algorithms) < 2):

            parser.error("--fs-consensus-algorithms requires at least 2 algorithms when --fs-algorithm is 'consensus' "
                         "(a consensus of 1 algorithm has no achievable min_support and silently keeps all features - see engine.ConsensusSelector).")

        if args.validation and not args.metadata_validation:

            parser.error("-mv/--metadata-validation is required when --validation is given.")

    elif args.command == 'ENSEMBLE':

        from .ENSEMBLE import ENSEMBLE as submodule

    elif args.command == 'VIEWER':

        from .VIEWER import VIEWER as submodule

    elif args.command == 'SLIC':

        from .SLIC import SLIC as submodule

    elif args.command == 'DaTrax':

        from .DaTrax import DaTrax as submodule

    elif args.command == 'FS':

        from .FS import FS as submodule

    elif args.command == 'HyPerTune':

        from .HyPerTune import HyPerTune as submodule

    elif args.command == 'PREDICT':

        from .PREDICT import PREDICT as submodule

    else:

        parser.print_help()
        return

    submodule.run(parser,args)


if __name__ =='__main__':

    main()