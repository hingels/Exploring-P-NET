"""Write pnet_reference.npz: the data, masks, trained weights and expected output of every step of P-NET.

Run it in the repository's Python 2.7 environment, with the weights of any default training:
    python _reference/make_reference.py my_model.h5
README.md in this folder describes the contents.
"""
from __future__ import print_function

import sys
from os.path import dirname, join, realpath

import numpy as np
import pandas as pd
import tensorflow as tf
from keras import backend as K

HERE = dirname(realpath(__file__))
sys.path.insert(0, dirname(HERE))
import pnet_one_file as pnet


def main(weights_file):
    # one thread, so that the same weights always give exactly the same file
    K.set_session(tf.Session(config=tf.ConfigProto(intra_op_parallelism_threads=1, inter_op_parallelism_threads=1)))
    x, y, samples, genes = pnet.load_data()
    masks, pathways = pnet.build_masks(genes, return_pathways=True)
    model = pnet.build_model(len(genes), masks)
    model.load_weights(weights_file)

    # Data, split and masks
    out = {'x': x.astype('uint8'), 'y': y.ravel().astype('uint8'),
           'sample_names': np.array(samples, 'U'), 'gene_names': np.array(genes, 'U')}
    for key, name in (('is_train', 'training_set_0'), ('is_validation', 'validation_set'), ('is_test', 'test_set')):
        out[key] = pnet.split(samples, name)
    names = pd.read_csv(join(pnet.REACTOME, 'ReactomePathways.txt'), sep='\t', header=None, index_col=0, encoding='utf-8')[1]
    for i in range(1, 6):
        out['h%d_pathway_ids' % i] = np.array(pathways[i - 1], 'U')
        out['h%d_pathway_names' % i] = np.array([names[p] for p in pathways[i - 1]], 'U')
        out['edges%d' % i] = np.argwhere(masks[i - 1]).astype('int32')

    # Weights and biases
    keys, variables = [], []
    for i in range(6):
        layer, head = model.get_layer('h%d' % i), model.get_layer('o_linear%d' % (i + 1))
        keys += ['w%d' % i, 'b%d' % i, 'v%d' % (i + 1), 'c%d' % (i + 1)]
        variables += [layer.w, layer.b, head.kernel, head.bias]

    def store(prefix, values):
        for key, value in zip(keys, values):
            out[prefix + key] = np.squeeze(value)

    store('', K.batch_get_value(variables))

    # One batch of 50 training samples: the output of every layer and head
    batch = np.random.RandomState(0).permutation(np.where(out['is_train'])[0])[:50]
    out['batch'] = batch
    tensors, tensor_keys = [], []
    for i in range(6):
        tensors += [model.get_layer('h%d' % i).output, model.get_layer('o_linear%d' % (i + 1)).output, model.outputs[i]]
        tensor_keys += ['out_h%d' % i, 'out_z%d' % (i + 1), 'out_o%d' % (i + 1)]
    for key, value in zip(tensor_keys, K.function([model.input], tensors)([x[batch]])):
        out[key] = np.squeeze(value)
    out['out_prediction'] = np.mean([out['out_o%d' % k] for k in range(1, 7)], axis=0)

    # The same batch: the loss and its parts, and the gradients
    labels = [y[batch]] * 6
    inputs, targets, sample_weights = model._standardize_user_data(x[batch], labels)
    feeds = model._feed_inputs + model._feed_targets + model._feed_sample_weights
    results = K.function(feeds, [model.total_loss] + model.metrics_tensors + K.gradients(model.total_loss, variables))(
        inputs + targets + sample_weights)
    out['loss_total'] = np.float32(results[0])
    out['loss_heads'] = np.array(results[1:7], 'float32')
    out['loss_l2'] = np.float32(results[0] - np.dot(pnet.HEAD_LOSS_WEIGHTS, out['loss_heads'].astype('float64')))
    store('grad_', results[7:])

    # Predictions and scores with these weights
    prediction = pnet.predict(model, x)
    train, test = out['is_train'], out['is_test']
    out['prediction_all'] = prediction
    out['threshold'] = np.float32(pnet.best_threshold(y[train], prediction[train]))
    out['test_auc'] = np.float32(pnet.roc_auc_score(y[test], prediction[test]))
    out['test_auprc'] = np.float32(pnet.average_precision_score(y[test], prediction[test]))

    # Last, because it changes the weights: one Adam step on the batch
    model.train_on_batch(x[batch], labels)
    store('step_', K.batch_get_value(variables))

    path = join(HERE, 'pnet_reference.npz')
    np.savez_compressed(path, **out)
    print('Wrote %d arrays to %s (test AUC %.3f)' % (len(out), path, out['test_auc']))


if __name__ == '__main__':
    if len(sys.argv) != 2 or sys.argv[1].startswith('-'):
        sys.exit(__doc__)
    main(sys.argv[1])
