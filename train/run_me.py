# Modified by hingels on 2026-11-30 from the original at https://github.com/marakeby/pnet_prostate_paper:
# added the --fix-terminal-pathways command-line option.
# Modified by hingels on 2026-12-15:
# added the --fix-class-weights, --fix-initial-weights, --fix-dropout and --fix-test-metrics command-line options.
import sys
from os.path import join, dirname, realpath
current_dir = dirname(realpath(__file__))
sys.path.insert(0, dirname(current_dir))
import os
import argparse
import imp
import inspect
import logging
import random
import timeit
import datetime
import numpy as np
import tensorflow as tf
from utils.logs import set_logging, DebugFolder
from config_path import PROSTATE_LOG_PATH, POSTATE_PARAMS_PATH
from pipeline.train_validate import TrainValidatePipeline
from pipeline.one_split import OneSplitPipeline
from pipeline.crossvalidation_pipeline import CrossvalidationPipeline
from pipeline.LeaveOneOut_pipeline import LeaveOneOutPipeline

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

parser = argparse.ArgumentParser(description='Train and evaluate the experiments listed in params_file_list.')
parser.add_argument('--fix-terminal-pathways', action='store_true',
                    help='build P-NET with the fix in data/pathways/reactome.py: a Reactome pathway whose only '
                         'children are at the same level or above becomes a leaf (it gets genes) instead of '
                         'vanishing from the network or becoming a node with no inputs. Results are written to '
                         'log folders with the suffix _fix_terminal_pathways.')
parser.add_argument('--fix-class-weights', action='store_true',
                    help='apply the class weights to every output of P-NET; without this, Keras ignores them. '
                         'Log folder suffix: _fix_class_weights.')
parser.add_argument('--fix-initial-weights', action='store_true',
                    help="scale each masked layer's initial weights by the number of inputs each node has, instead of "
                         "the square root of the layer's number of weights. Log folder suffix: _fix_initial_weights.")
parser.add_argument('--fix-dropout', action='store_true',
                    help="apply P-NET's dropout during training (not during prediction); without this, it is never "
                         'applied. Log folder suffix: _fix_dropout.')
parser.add_argument('--fix-test-metrics', action='store_true',
                    help='for one-split experiments evaluated on the test set, score the test set alone instead of the '
                         'test and validation sets together. Log folder suffix: _fix_test_metrics.')
args = parser.parse_args()
# the fixes can be combined; each one that is on adds its suffix to the log folder
FIXES = ['fix_terminal_pathways', 'fix_class_weights', 'fix_initial_weights', 'fix_dropout', 'fix_test_metrics']
FIX_SUFFIX = ''.join('_' + fix for fix in FIXES if getattr(args, fix))


def enable_fix(fix, params):
    # turn one fix on for everything in the experiment it applies to, and return how many things that was;
    # model fixes are stored in the model's parameters, so saved models rebuild with the same settings
    if fix == 'fix_test_metrics':
        applies = params.pipeline['type'] == 'one_split' and params.pipeline['params'].get('eval_dataset') == 'test'
        if applies:
            params.pipeline['params'][fix] = True
        return int(applies)
    models = [params.models] if isinstance(params.models, dict) else params.models
    n = 0
    for m in models:
        p = m.get('params') if isinstance(m, dict) else None
        if not isinstance(p, dict):
            continue
        if fix == 'fix_class_weights':  # neural networks with class weights and several outputs
            fitting = p.get('fitting_params') or {}
            if fitting.get('class_weight') is not None and fitting.get('n_outputs', 1) > 1:
                fitting[fix] = True
                n += 1
        elif p.get('build_fn') is not None and fix in inspect.getargspec(p['build_fn']).args:  # P-NET builders
            p['model_params'][fix] = True
            n += 1
    return n


random_seed = 234
random.seed(random_seed)
np.random.seed(random_seed)
tf.random.set_random_seed(random_seed)

timeStamp = '_{0:%b}-{0:%d}_{0:%H}-{0:%M}'.format(datetime.datetime.now())

def elapsed_time(start_time, end_time):
    elapsed_time = end_time - start_time
    elapsed_mins = int(elapsed_time / 60)
    elapsed_secs = int(elapsed_time - (elapsed_mins * 60))
    return elapsed_mins, elapsed_secs

params_file_list = []

# pnet
params_file_list.append('./pnet/onsplit_average_reg_10_tanh_large_testing')
# params_file_list.append('./pnet/onsplit_average_reg_10_tanh_large_testing_inner')
# params_file_list.append('./pnet/crossvalidation_average_reg_10_tanh')
#
# # other ML models
# params_file_list.append('./compare/onsplit_ML_test')
# params_file_list.append('./compare/crossvalidation_ML_test')
#
# # dense
# params_file_list.append('./dense/onesplit_number_samples_dense_sameweights')
# params_file_list.append('./dense/onsplit_dense')
#
# # number_samples
# params_file_list.append('./number_samples/crossvalidation_average_reg_10')
## params_file_list.append('./number_samples/crossvalidation_average_reg_10_tanh')
# params_file_list.append('./number_samples/crossvalidation_number_samples_dense_sameweights')
#
# # external_validation
# params_file_list.append('./external_validation/pnet_validation')
#
# #reviews------------------------------------
# #LOOCV
# params_file_list.append('./review/LOOCV_reg_10_tanh')
# #ge
# params_file_list.append('./review/onsplit_average_reg_10_tanh_large_testing_ge')
# #fusion
# params_file_list.append('./review/fusion/onsplit_average_reg_10_tanh_large_testing_TMB')
# params_file_list.append('./review/fusion/onsplit_average_reg_10_tanh_large_testing_fusion')
# params_file_list.append('./review/fusion/onsplit_average_reg_10_tanh_large_testing_fusion_zero')
# params_file_list.append('./review/fusion/onsplit_average_reg_10_tanh_large_testing_inner_fusion_genes')
#
# #single copy
# params_file_list.append('./review/9single_copy/onsplit_average_reg_10_tanh_large_testing_single_copy')
# params_file_list.append('./review/9single_copy/crossvalidation_average_reg_10_tanh_single_copy')
#
# #custom arch
# params_file_list.append('./review/10custom_arch/onsplit_kegg')
#
# #learning rate
# params_file_list.append('./review/learning_rate/onsplit_average_reg_10_tanh_large_testing_inner_LR')

# hotspot
# params_file_list.append('./review/9hotspot/onsplit_average_reg_10_tanh_large_testing_hotspot')
# params_file_list.append('./review/9hotspot/onsplit_average_reg_10_tanh_large_testing_count')

# cancer genes
# params_file_list.append('./review/onsplit_average_reg_10_tanh_large_testing')
# params_file_list.append('./review/onsplit_average_reg_10_cancer_genes_testing')
# params_file_list.append('./review/crossvalidation_average_reg_10_tanh_cancer_genes')

# review 2 (second iteration of reviews)
# params_file_list.append('./review/cnv_burden_training/onsplit_average_reg_10_tanh_large_testing_TMB2')
# params_file_list.append('./review/cnv_burden_training/onsplit_average_reg_10_tanh_large_testing_account_zero2')
# params_file_list.append('./review/cnv_burden_training/onsplit_average_reg_10_tanh_large_testing_TMB_cnv')
# params_file_list.append('./review/cnv_burden_training/onsplit_average_reg_10_tanh_large_testing_cnv_burden2')

for params_file in params_file_list:
    log_dir = join(PROSTATE_LOG_PATH, params_file)
    log_dir = log_dir + FIX_SUFFIX
    set_logging(log_dir)
    params_file = join(POSTATE_PARAMS_PATH, params_file)
    logging.info('random seed %d' % random_seed)
    params_file_full = params_file + '.py'
    print params_file_full
    params = imp.load_source(params_file, params_file_full)
    for fix in FIXES:
        if getattr(args, fix):
            n_fixed = enable_fix(fix, params)
            logging.info('%s enabled (applies to %d part(s) of the experiment)' % (fix, n_fixed))
            if n_fixed == 0:
                logging.warning('--%s has no effect on %s: nothing in it uses the code this fixes'
                                % (fix.replace('_', '-'), params_file))

    DebugFolder(log_dir)
    if params.pipeline['type'] == 'one_split':
        pipeline = OneSplitPipeline(task=params.task, data_params=params.data, model_params=params.models,
                                    pre_params=params.pre, feature_params=params.features,
                                    pipeline_params=params.pipeline,
                                    exp_name=log_dir)

    elif params.pipeline['type'] == 'crossvalidation':
        pipeline = CrossvalidationPipeline(task=params.task, data_params=params.data, feature_params=params.features,
                                           model_params=params.models, pre_params=params.pre,
                                           pipeline_params=params.pipeline, exp_name=log_dir)
    elif params.pipeline['type'] == 'Train_Validate':
        pipeline = TrainValidatePipeline(data_params=params.data, model_params=params.models, pre_params=params.pre,
                                         feature_params=params.features, pipeline_params=params.pipeline,
                                         exp_name=log_dir)

    elif params.pipeline['type'] == 'LOOCV':
        pipeline = LeaveOneOutPipeline(task=params.task, data_params=params.data, feature_params=params.features,
                                       model_params=params.models, pre_params=params.pre,
                                       pipeline_params=params.pipeline, exp_name=log_dir)
    start = timeit.default_timer()
    pipeline.run()
    stop = timeit.default_timer()
    mins, secs = elapsed_time(start, stop)
    logging.info('Elapsed Time: {}m {}s'.format(mins, secs))
