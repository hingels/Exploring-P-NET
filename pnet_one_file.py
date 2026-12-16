"""P-NET in one file: the network that train/run_me.py trains by default, without the options it doesn't use.

Read it from top to bottom: data -> Reactome masks -> network -> training -> prediction. Nothing is imported from the
rest of the repository. Comments starting with "Original:" say where the full version of each step is.

Run it in the repository's Python 2.7 environment (see README.md), from any folder:
    python pnet_one_file.py                            train for 300 epochs, then score the test samples
    python pnet_one_file.py --save my_model.h5         ... and save the trained weights
    python pnet_one_file.py --weights my_model.h5      skip training and score saved weights
--weights also accepts the P-net_ALL.h5 files that run_me.py saves.

Written by hingels on 2026-12-15, condensed from https://github.com/marakeby/pnet_prostate_paper (GPL-2.0, see LICENSE).
"""
from __future__ import print_function

import argparse
import re
from os.path import dirname, join, realpath

import networkx as nx
import numpy as np
import pandas as pd
import tensorflow as tf
from keras import backend as K
from keras.activations import tanh
from keras.callbacks import LearningRateScheduler
from keras.engine import Layer, Model
from keras.layers import Activation, Dense, Input
from keras.regularizers import l2
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score

DATABASE = join(dirname(realpath(__file__)), '_database')
PROSTATE = join(DATABASE, 'prostate')
REACTOME = join(DATABASE, 'pathways', 'Reactome')

# Settings. Original: train/params/P1000/pnet/onsplit_average_reg_10_tanh_large_testing.py
N_PATHWAY_LAYERS = 5
LAYER_L2 = 0.001                                  # h0 to h5
HEAD_L2 = [0.005, 0.01, 0.01, 0.01, 0.01, 0.01]   # o1 to o6
HEAD_LOSS_WEIGHTS = [2, 7, 20, 54, 148, 400]      # o1 to o6: the deeper the layer, the more its head counts
EPOCHS, BATCH_SIZE = 300, 50


# ---------------------------------------------------------------------------------------------------------------------
# 1. Data: one row per tumor sample, three columns (0 or 1) per gene
# Original: data/prostate_paper/data_reader.py
# ---------------------------------------------------------------------------------------------------------------------

def load_data():
    """Return x (samples, 3 * genes), y (samples, 1; 1 = metastatic), the sample names and the gene names."""
    mutations = pd.read_csv(join(PROSTATE, 'processed', 'P1000_final_analysis_set_cross_important_only.csv'), index_col=0)
    copy_number = pd.read_csv(join(PROSTATE, 'processed', 'P1000_data_CNA_paper.csv'), index_col=0)
    response = pd.read_csv(join(PROSTATE, 'processed', 'response_paper.csv'), index_col='id')['response'].dropna()

    # Genes: on the selected list, protein-coding, and in at least one of the two tables.
    # Their order is the order of a Python 2 set. It has no meaning, but saved weights depend on it.
    selected = list(pd.read_csv(join(DATABASE, 'genes', 'tcga_prostate_expressed_genes_and_cancer_genes.csv'))['genes'])
    coding = pd.read_csv(join(DATABASE, 'genes', 'HUGO_genes', 'protein-coding_gene_with_coordinate_minimal.txt'),
                         sep='\t', header=None)[3]
    in_mutations = set(list(set(mutations.columns).intersection(selected)))
    in_copy_number = set(list(set(copy_number.columns).intersection(selected)))
    genes = list(set.union(in_mutations, in_copy_number, in_copy_number).intersection(set(coding.unique())))

    # Samples: in both tables and with a known response
    samples = [s for s in mutations.index if s in copy_number.index and s in response.index]
    mutations = mutations.loc[samples].reindex(columns=genes).values
    copy_number = copy_number.loc[samples].reindex(columns=genes).values

    # A gene missing from a table is NaN there, and every comparison with NaN is False, so it becomes 0
    with np.errstate(invalid='ignore'):
        features = [mutations > 0,        # has an important mutation
                    copy_number == -2,    # deep deletion (single-copy loss, -1, is ignored)
                    copy_number == 2]     # high amplification (low-level gain, 1, is ignored)
    # (samples, genes, 3) -> (samples, 3 * genes): gene 1's three columns, then gene 2's three columns, ...
    x = np.stack(features, axis=2).reshape(len(samples), -1).astype('float32')
    y = response.loc[samples].values.reshape(-1, 1)
    return x, y, np.array(samples), genes


def split(samples, name):
    """True for the samples in one of the fixed splits: training_set_0, validation_set or test_set."""
    return np.isin(samples, pd.read_csv(join(PROSTATE, 'splits', name + '.csv'))['id'])


# ---------------------------------------------------------------------------------------------------------------------
# 2. Masks: which gene may connect to which pathway, and which pathway to which parent pathway
# Original: data/pathways/reactome.py, and get_layer_maps in model/builders/builders_utils.py
# ---------------------------------------------------------------------------------------------------------------------

def reactome_network():
    """Reactome's human pathways as a graph from 'root' down, with every branch stretched to exactly five levels."""
    relations = pd.read_csv(join(REACTOME, 'ReactomePathwaysRelation.txt'), sep='\t')
    relations.columns = ['parent', 'child']
    human = relations[relations['parent'].str.contains('HSA')]
    graph = nx.from_pandas_edgelist(human, 'parent', 'child', create_using=nx.DiGraph())
    graph.add_edges_from([('root', n) for n, degree in list(graph.in_degree()) if degree == 0])

    # Keep the pathways at most five steps from the root. Where a branch ends early, extend it with copies of its last
    # pathway (X -> X_copy1 -> X_copy2 ...) so that it reaches level 5, the level that connects to the genes.
    graph = nx.ego_graph(graph, 'root', radius=N_PATHWAY_LAYERS)
    depth = nx.single_source_shortest_path_length(graph, 'root')
    # Erratum: a pathway whose only children are at its own level or above isn't counted as a last pathway here, so it
    # gets no copies and no genes. Fixed by --fix-terminal-pathways in run_me.py.
    for last in [n for n, degree in list(graph.out_degree()) if degree == 0]:
        chain = [last] + [last + '_copy' + str(i + 1) for i in range(N_PATHWAY_LAYERS - depth[last])]
        graph.add_edges_from(zip(chain[:-1], chain[1:]))
    return graph


def build_masks(genes, return_pathways=False):
    """Return five 0/1 matrices: genes x h1 pathways, h1 x h2, h2 x h3, h3 x h4 and h4 x h5 (top-level pathways).

    With return_pathways, also return the pathway IDs of h1 to h5, in the order of their nodes.
    """
    graph = reactome_network()

    def pathway_id(node):
        return re.sub('_copy.*', '', node)

    # The genes of each pathway. Each line of the file: pathway name, pathway ID, a label, then the genes.
    genes_of = {}
    with open(join(REACTOME, 'ReactomePathways.gmt')) as f:
        for line in f:
            fields = line.strip().split('\t')
            genes_of.setdefault(fields[1], []).extend(fields[3:])

    # What feeds each pathway, one dictionary per layer. h1 is level 5 and is fed by genes.
    feeds = [{}]
    for node in [n for n, degree in graph.out_degree() if degree == 0]:
        feeds[0][pathway_id(node)] = genes_of.get(pathway_id(node), [])
    # h2 to h5 are levels 4 to 1, and are fed by their child pathways.
    for level in range(N_PATHWAY_LAYERS - 1, 0, -1):
        at_level = set(nx.ego_graph(graph, 'root', radius=level))   # everything up to this level ...
        at_level -= set(nx.ego_graph(graph, 'root', radius=level - 1))  # ... minus everything above it
        layer = {}
        for node in list(at_level):
            layer[pathway_id(node)] = [pathway_id(child) for child in graph.successors(node)]
        feeds.append(layer)

    masks, layers, below = [], [], genes
    for layer in feeds:
        row = dict((name, i) for i, name in enumerate(below))
        pathways = list(layer.keys())  # a Python 2 dictionary's order: no meaning, but saved weights depend on it
        mask = np.zeros((len(below), len(pathways)), dtype='float32')
        for column, pathway in enumerate(pathways):
            for name in layer[pathway]:
                if name in row:  # skip genes that aren't inputs, and children that aren't in the layer below
                    mask[row[name], column] = 1
        masks.append(mask)
        layers.append(pathways)
        below = pathways
    return (masks, layers) if return_pathways else masks


# ---------------------------------------------------------------------------------------------------------------------
# 3. Network
# Original: model/layers_custom.py (the two layers), get_pnet in model/builders/builders_utils.py (the network) and
# build_pnet2 in model/builders/prostate_models.py (compiling it)
# ---------------------------------------------------------------------------------------------------------------------

class Diagonal(Layer):
    """h0, the gene layer: each gene's node sees only that gene's three inputs. h = tanh(w1 x1 + w2 x2 + w3 x3 + b)"""

    def __init__(self, n_genes, **kwargs):
        self.n_genes = n_genes
        super(Diagonal, self).__init__(**kwargs)

    def build(self, input_shape):
        # Erratum: Keras sets the starting range from a weight array's shape. These weights are a flat list rather than
        # a matrix, so the range is wrong, here and in SparseTF. Fixed by --fix-initial-weights in run_me.py.
        self.w = self.add_weight(name='kernel', shape=(input_shape[1],), initializer='lecun_uniform',
                                 regularizer=l2(LAYER_L2))
        self.b = self.add_weight(name='bias', shape=(self.n_genes,), initializer='zeros')
        super(Diagonal, self).build(input_shape)

    def call(self, x):
        weighted = K.reshape(x * self.w, (-1, self.n_genes, 3))
        return tanh(K.sum(weighted, axis=2) + self.b)

    def compute_output_shape(self, input_shape):
        return input_shape[0], self.n_genes


class SparseTF(Layer):
    """h1 to h5, the pathway layers: a normal dense layer whose weight matrix is 0 wherever the mask is 0.

    Only the weights the mask allows exist. They are kept as a flat list and placed in the full matrix when needed.
    """

    def __init__(self, mask, **kwargs):
        self.mask_shape = mask.shape
        self.edges = np.argwhere(mask)  # one (row, column) pair per allowed connection
        super(SparseTF, self).__init__(**kwargs)

    def build(self, input_shape):
        self.w = self.add_weight(name='kernel_vector', shape=(len(self.edges),), initializer='lecun_uniform',
                                 regularizer=l2(LAYER_L2))
        self.b = self.add_weight(name='bias', shape=(self.mask_shape[1],), initializer='zeros')
        super(SparseTF, self).build(input_shape)

    def call(self, h):
        matrix = tf.scatter_nd(self.edges, self.w, self.mask_shape)
        return tanh(K.dot(h, matrix) + self.b)

    def compute_output_shape(self, input_shape):
        return input_shape[0], self.mask_shape[1]


def build_model(n_genes, masks):
    inputs = Input(shape=(3 * n_genes,), name='inputs')
    h = inputs
    outputs = []
    for i in range(N_PATHWAY_LAYERS + 1):
        # The main path: inputs -> h0 (genes) -> h1 -> ... -> h5 (top-level pathways)
        if i == 0:
            h = Diagonal(n_genes, name='h0')(h)
        else:
            h = SparseTF(masks[i - 1], name='h%d' % i)(h)
        # A side head on every layer: one sigmoid neuron that sees the whole layer and predicts the response by itself
        z = Dense(1, kernel_regularizer=l2(HEAD_L2[i]), name='o_linear%d' % (i + 1))(h)
        outputs.append(Activation('sigmoid', name='o%d' % (i + 1))(z))
        # Erratum: the original has a dropout layer here (rate 0.5 after h0, 0.1 after the others), but calls it with
        # training=False, which turns it off during training too. Leaving it out gives the same network. Fixed by
        # --fix-dropout in run_me.py.

    model = Model(inputs=inputs, outputs=outputs)
    # Loss = the sum of each head's cross-entropy times its weight, plus the L2 penalties
    model.compile(optimizer='Adam', loss='binary_crossentropy', loss_weights=HEAD_LOSS_WEIGHTS)
    return model


# ---------------------------------------------------------------------------------------------------------------------
# 4. Training and prediction
# Original: model/nn.py
# ---------------------------------------------------------------------------------------------------------------------

def learning_rate(epoch, current=None):
    """Start at 0.001 and divide by 4 every 50 epochs."""
    return 0.001 * 0.25 ** ((1 + epoch) // 50)


def train(model, x, y, epochs=EPOCHS):
    # Every head learns the same labels.
    # Erratum: the original computes class weights, but in a form Keras ignores for a model with several outputs, so none
    # are used here. Fixed by --fix-class-weights in run_me.py.
    model.fit(x, [y] * len(model.outputs), epochs=epochs, batch_size=BATCH_SIZE, shuffle=True, verbose=2,
              callbacks=[LearningRateScheduler(learning_rate)])


def predict(model, x):
    """The probability that each sample is metastatic: the mean of the six heads."""
    return np.mean(model.predict(x), axis=0).ravel()


def best_threshold(y, scores):
    """The cutoff with the best F1 score. It is chosen on the training samples."""
    thresholds = np.arange(0.1, 0.9, 0.01)
    return thresholds[np.argmax([f1_score(y, scores > t) for t in thresholds])]


def main():
    parser = argparse.ArgumentParser(description='P-NET in one file. Trains the network, or scores saved weights.')
    parser.add_argument('--weights', help='score these saved weights (.h5) instead of training')
    parser.add_argument('--save', help='save the trained weights to this .h5 file')
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    args = parser.parse_args()
    np.random.seed(20080808)
    tf.set_random_seed(234)

    x, y, samples, genes = load_data()
    masks = build_masks(genes)
    model = build_model(len(genes), masks)
    model.summary()

    in_training, in_test = split(samples, 'training_set_0'), split(samples, 'test_set')
    if args.weights:
        model.load_weights(args.weights)
    else:
        train(model, x[in_training], y[in_training], args.epochs)
        if args.save:
            model.save_weights(args.save)

    threshold = best_threshold(y[in_training], predict(model, x[in_training]))
    # Erratum: run_me.py scores the test and validation samples together unless --fix-test-metrics is on. This scores
    # the test samples alone.
    truth, scores = y[in_test].ravel(), predict(model, x[in_test])
    print('%d test samples: AUC %.3f, AUPRC %.3f, accuracy %.3f (threshold %.2f)' % (
        len(truth), roc_auc_score(truth, scores), average_precision_score(truth, scores),
        accuracy_score(truth, scores >= threshold), threshold))


if __name__ == '__main__':
    main()
