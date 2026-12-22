# P-NET, with interactive network maps

This repository is a modified copy of [marakeby/pnet_prostate_paper](https://github.com/marakeby/pnet_prostate_paper), the code for P-NET by Elmarakeby et al. It adds two interactive visualizations, the scripts that generate their data, diagrams of its gradients, a table of the notation, a comparison with other networks, optional fixes for errors in the original code, and fixes that let the training environment install on current Macs. It is not affiliated with or endorsed by the original authors.

> **Where the original README starts:** this section covers only what this copy adds. Everything below the [**ORIGINAL README**](#original-readme) banner was written by the original authors and is unchanged.

## Errata found and fixed

The fixes that change training or scoring are off by default, so without any flags you still get the original network, training and metrics. Each item states its status and has a number, which the [layer map](_plots/layer_map) and the [network comparison](#network-comparison) use too. The layer map marks the same errata, except the `h5py` typo, in magenta.

- **Erratum 1: two layers do nothing** (not fixed): the code builds a seventh side head on the raw inputs (`o_linear0`) and a dropout layer after h5, but neither is connected to the model's outputs.
- **Erratum 2: pathways are left out of the network** (fix available, off by default: `--fix-terminal-pathways`): the original code leaves some Reactome pathways out, or gives them no inputs, when their only children sit at the same level or above. The fix gives these pathways their genes.
- **Erratum 3: dropout is never applied** (fix available, off by default: `--fix-dropout`): the configuration asks for dropout of 0.5 after the gene layer and 0.1 after the pathway layers. It also sets `dropout_testing: False`, meaning no dropout at prediction time, but `get_pnet` passes that to Keras as `training=False`, which turns dropout off during training too. The fix applies it during training only.
- **Erratum 4: a single `dropout` value becomes the wrong rate** (not fixed): `get_pnet` expands it into copies of the L2 setting instead of the dropout rate, so there would be no dropout even with `--fix-dropout` (Erratum 3). The P-NET configurations in this repository pass a list, so they are unaffected.
- **Erratum 5: class weights are ignored** (fix available, off by default: `--fix-class-weights`): `class_weight='auto'` computes balanced weights, but Keras 2.2.4 looks them up by output name for a model with several outputs. They are keyed by class, so P-NET trains unweighted. The fix applies them to all six outputs, and only in training: each training sample's term in every output's loss is multiplied by its class's weight (0.75 for primary, 1.52 for metastatic). The factor is the same for every output, so it doesn't weight the outputs against each other, and their loss coefficients are unchanged. The prediction is still the plain mean of the six outputs, and validation and test scores and the decision threshold are unweighted.
- **Erratum 6: initial weights have the wrong range** (fix available, off by default: `--fix-initial-weights`): the masked layers store their weights as one flat vector, so Keras derives the LeCun range from the square root of the vector's length instead of each node's number of inputs. Most weights start too small (the gene layer within ±0.134 instead of ±1.0), and those of the largest pathways start too large. The fix uses each node's own number of inputs.
- **Erratum 7: "test" metrics include the validation set** (fix available, off by default: `--fix-test-metrics`): with `eval_dataset: 'test'`, the code scores the 102 test and 102 validation samples together. The fix scores the test samples alone.
- **Erratum 8: `h5py` version typo** (fixed): `2.9.0l.c` → `2.9.0` in `environment.yml`.

The flags can be combined:

```sh
cd ./train
python run_me.py --fix-terminal-pathways --fix-class-weights --fix-initial-weights --fix-dropout --fix-test-metrics
```

This needs the Python 2.7 environment and data files described in the original README. Each flag adds its name to the log folder (such as `_fix_class_weights`), so results don't overwrite each other.

The effect of the training fixes, averaged over 20 trainings with different random seeds:

| Training flags | Test AUC | Validation AUC | Test AUPRC | Test accuracy |
|---|---|---|---|---|
| None (original P-NET) | 0.938 | 0.927 | 0.893 | 0.865 |
| `--fix-terminal-pathways` (Erratum 2) | 0.935 | 0.926 | 0.888 | 0.865 |
| `--fix-dropout` (Erratum 3) | 0.948 | 0.919 | 0.898 | 0.883 |
| `--fix-class-weights` (Erratum 5) | 0.923 | 0.928 | 0.879 | 0.858 |
| `--fix-initial-weights` (Erratum 6) | 0.920 | 0.921 | 0.877 | 0.852 |

The test and validation sets have 102 samples each, so small differences can be chance. With the two sets pooled, no fix scores clearly differently from the original. The dropout fix (Erratum 3) scores higher on the test set but lower on the validation set. Combinations of the fixes to Errata 3, 5 and 6 were trained too. None beats the original, and those that include the initial-weight fix (Erratum 6) score lower (pooled AUC differences −0.015 to −0.019; all three 95% ranges are below 0, one only just). The figures leave the combinations out, but their scores are in [`scores.csv`](_plots/network_comparison/scores.csv). The other settings, such as the learning rate and regularization, were not re-tuned. These trainings used a faster reimplementation, described under [Network comparison](#network-comparison), not `run_me.py`.

## Other changes this copy makes

**Added: P-NET in one file**

[`pnet_one_file.py`](pnet_one_file.py) builds, trains and scores the same network as `train/run_me.py` does by default, in one commented script without the options that run doesn't use. It is the easiest place to start reading the code. Given the same saved weights, it makes exactly the same predictions as the original code.

```sh
python pnet_one_file.py --save my_model.h5      # train and save the weights
python pnet_one_file.py --weights my_model.h5   # score saved weights
```

**Added: two visualizations**

- **P-NET Layer Map** ([`_plots/layer_map`](_plots/layer_map)) shows every node and every masked connection in P-NET, with Reactome pathway names. It can also show alternative networks, including one that places Reactome's reactions between the genes and the pathways.
- **Reactome Reaction Graph** ([`_plots/reaction_graph`](_plots/reaction_graph)) is a force-directed graph of Reactome's 11,653 human reactions (release 65). Links show reaction order and shared molecules.

**Added: dependency graph and index table**

[`_plots/dependency_graph`](_plots/dependency_graph) has diagrams ([PDF](_plots/dependency_graph/dependency_graph.pdf), [LaTeX source](_plots/dependency_graph/dependency_graph.tex)) of how P-NET's loss depends on each of its parameters. Page 1 shows one layer, with the derivative on each arrow. Page 2 shows the whole network, and pages 3–9 follow the backward pass from the last layer to the first. `index.html` is an interactive version: hover over a quantity to see how the loss depends on it, or step through the backward pass ([how to open it](#run-the-visualizations-locally)).

[`_plots/index_matrix`](_plots/index_matrix) has a one-page table ([PDF](_plots/index_matrix/index_matrix.pdf), [LaTeX source](_plots/index_matrix/index_matrix.tex)) of the quantities in P-NET's equations. It gives each one's meaning, shape and indices, and the range of each index. Outlined cells pick which array is meant, such as one layer's weights. Colored cells pick a position within that array, and the matching color in the Shape column marks the dimension they run over. *i<sub>l</sub>*, *j<sub>l</sub>* and *p<sub>l</sub>* all number the nodes of layer *l*; the different letters keep them apart within an equation.

<img src="_plots/index_matrix/index_matrix.png" alt="Table of the quantities in P-NET's equations, with the indices each one uses, its shape and a brief description" width="700">

<a id="network-comparison"></a>**Added: network comparison**

[`_plots/network_comparison`](_plots/network_comparison) compares the setups above with other networks, numbered as ideas. Setups that differ only in something an idea or erratum doesn't specify, such as the heads' loss coefficients, share its name. Each setup was trained 20 times. [`figures.html`](_plots/network_comparison/figures.html) shows every figure with a caption.

- **Idea 1: no repeats.** The original and single-head (Idea 6) networks without P-NET's repeated nodes. The original copies a pathway into every layer between its genes and its parent, and each of the 1,144 copies applies its own weight, bias and tanh, so one pathway has several different activations. Idea 1 removes the copies' weights, biases and tanh, so they pass the pathway's value on unchanged, which is the same as an edge that skips layers.
- **Idea 2: heads read each pathway once.** A head reads a pathway only at its first (lowest) node, not at its repeats in later layers.
- **Idea 3: forced deletion and amplification signs.** The original network, but after every training step, deep-deletion weights above 0 and amplification weights below 0 are set to 0, so a deletion can only lower a gene's value and an amplification can only raise it. Mutation weights stay free, because a mutation can inactivate or activate a gene. Pathway weights stay free too, because a gene or pathway can have either effect on the next node.
- **Idea 4: pathway signs.** Each pathway-to-pathway weight is positive, or negative where the child pathway's name says it works against its parent, such as "Negative regulation of MET activity" ([`sign_masks.py`](_plots/network_comparison/sign_masks.py) lists all 26).
- **Idea 5: no biases** in the gene and pathway layers.
- **Activity levels (Ideas 3–5):** an attempt to make each activation readable as an activity level. Deletion and amplification weights have forced signs (here by softplus), pathway weights have Idea 4's signs, and without biases a sample without alterations gives exactly 0 everywhere. Gene-to-pathway and head weights stay free. Two more setups help explain its scores: the same network with biases (Ideas 3 and 4), and the original without biases (Idea 5).
- **Idea 6: single head.** The original network with one output head that reads all six layers together, instead of one head per layer.
- **Idea 7: longest route.** The layer map's "All pathways, longest route from the top, no level limit" network, which has 12 pathway layers instead of 5.

![Scores of every training, for each setup](_plots/network_comparison/2_scores_by_seed.png)

- **Removing the repeats (Idea 1) changes the scores very little.** Without them, the original's test AUC is 0.935 (0.936 if the heads read each pathway only once, Idea 2) against 0.938, and the single head's (Ideas 1, 2 and 6) is 0.909 against 0.908. Each pathway then has one activation, which makes it easier to interpret. In one trained original network, about half of the copies had a negative weight, which reverses the pathway's direction from one layer to the next.
- **The sign of an activation is arbitrary, and can be fixed after training.** Because tanh(−x) = −tanh(x), negating a node's incoming weights, its bias and its outgoing weights changes no prediction. About half of the original network's gene weights of each kind are negative, and between two trainings a gene or pathway rises and falls in the same direction only 50% of the time. [`align_signs.py`](_plots/network_comparison/align_signs.py) flips nodes after training so that genes follow amplification minus deletion, and pathways follow the sum of the nodes that feed them. The predictions stay identical, and agreement rises to 95% for genes and 85–88% for pathways. Genes with no copy-number change in the training samples (about a third) have nothing to set their direction, so for them a positive value only means "mutated". Flipping also can't fix a gene whose deletion and amplification weights have the same sign: 31% of the deletion weights and 18% of the amplification weights still go against the rule.
- **Forcing the deletion and amplification signs (Idea 3) costs no measurable accuracy.** The AUC on test and validation samples together is 0.934 against 0.931 (95% range of the difference: −0.007 to +0.014), but it varies more from training to training. In 1 of 20 trainings, the androgen receptor's (AR) amplification weight got stuck at 0, and that training scored 0.886. The pathways' directions are still arbitrary, so this network needs flipping too.
- **Removing the biases (Idea 5) is what hurts the activity-level network (Ideas 3–5).** On test and validation samples together it scores an AUC of 0.896 against the original's 0.931 (95% range of the difference: −0.067 to −0.007). With biases (Ideas 3 and 4) it scores 0.925 (−0.028 to +0.017), while the original without biases (Idea 5) scores 0.864. Biases aren't an obstacle to reading 0 as "unaltered": subtract each node's value for a sample without alterations after training.
- **The activity-level network still doesn't settle the pathways' directions.** Two trainings agree on a pathway's direction only 50% of the time. Its sign rules link the pathway nodes into 23 groups, and flipping a whole group, by negating its gene-to-pathway and head weights, changes no prediction and breaks no rule. Choosing the best direction for each group only raises agreement to 55–60%, because the free gene-to-pathway weights also differ between trainings.
- **The single head (Idea 6) gives mixed results.** Its main version scores lower than the original on the test set (AUC 0.908 against 0.938) but higher on the validation set (0.933 against 0.927). With the two sets pooled, the difference could be chance (−0.012, 95% range −0.032 to +0.006). Loss coefficients 10 times smaller or larger give the same pattern.
- **The single head uses every layer.** The pathway layers supply about 80% of the gap between its scores for metastatic and primary samples, and the genes supply [the other 20%](_plots/network_comparison/6_single_head_by_layer.png).
- **The longest-route network (Idea 7) did not beat the original.** Its main version has a test AUC of 0.923 against 0.938, a gap that could be chance (95% range −0.053 to +0.018), and it also scores lower on the validation set.
- **Its result depends on the loss coefficients of its output heads.** The original's six heads have loss coefficients from 2 to 400, with no rule for 13 heads. The main version spreads the same range over all 13. Of the two alternatives, one matches the original's test AUC but not its validation AUC, and the other barely learns.

The folder also has [ROC and precision-recall curves for the longest-route network](_plots/network_comparison/1_roc_and_precision_recall.png), [ROC](_plots/network_comparison/3_roc_all_setups.png) and [precision-recall](_plots/network_comparison/4_precision_recall_all_setups.png) curves for each setup, the [score of each output head](_plots/network_comparison/5_auc_by_head.png) and [every training's scores](_plots/network_comparison/scores.csv). `train_networks.py` is the faster trainer (Python 3 with Numba), with hand-written gradients. It matches the predictions, losses and gradients of `pnet_one_file.py` to within rounding. It needs the [reference file](_reference).

**Added: data scripts**

The scripts that generate the visualizations' data are in [`analysis/sup`](analysis/sup): `export_layer_graph.py`, `export_reaction_graph.py`, `reactome_coverage.py`, `reactome_dump_extract.py`, `reactome_reactions.py` and `settle_reaction_layout.js`.

**Changed: `environment.yml`**

The original file doesn't install on Apple Silicon Macs running current macOS. The changes:

- **h5py:** fixed a version typo, `2.9.0l.c` → `2.9.0`.
- **pandas:** now comes from conda-forge. Anaconda's pandas 0.23.4 package for macOS contains 8 zero-filled binary files, so pandas can't be imported.
- **Compiled packages:** matplotlib, psutil and bottleneck now come from conda instead of pip, so nothing needs a compiler. matplotlib is 2.2.3 instead of 2.2.4, and psutil is 5.6.7 instead of 5.8.0.
- **Other pins:** pinned `decorator` and `autograd`, because their newest versions no longer support Python 2.7.

The same file also resolves on Linux.

## Train P-NET on an Apple Silicon Mac

TensorFlow 1.12 has no Apple Silicon build, so the environment uses Intel packages that run through Rosetta 2.

1. Create the environment from the top-level folder:
   ```sh
   CONDA_SUBDIR=osx-64 conda env create --name pnet_env --file=environment.yml
   ```
2. Patch one file in the environment. On recent macOS (macOS 27 here), the copy of joblib bundled with scikit-learn 0.20.1 fails on import, because it looks up a system function (`AbsoluteToNanoseconds`) that macOS no longer provides. This replaces the lookup with an equivalent calculation:
   ```sh
   python3 - "$(conda info --base)/envs/pnet_env/lib/python2.7/site-packages/sklearn/externals/joblib/externals/loky/backend/_posix_wait.py" <<'EOF'
   import sys
   path = sys.argv[1]
   code = open(path).read()
   old = """    absolute_to_nanoseconds = CoreServices.AbsoluteToNanoseconds
       absolute_to_nanoseconds.restype = ctypes.c_uint64
       absolute_to_nanoseconds.argtypes = [ctypes.c_uint64]
   """
   new = """    class _Timebase(ctypes.Structure):
           _fields_ = [('numer', ctypes.c_uint32), ('denom', ctypes.c_uint32)]
       _tb = _Timebase()
       libSystem.mach_timebase_info(ctypes.byref(_tb))

       def absolute_to_nanoseconds(t):
           return t * _tb.numer // _tb.denom
   """
   assert code.count(old) == 1, 'unexpected file contents'
   open(path, 'w').write(code.replace(old, new))
   EOF
   ```
3. Download and extract the data files as described in the original README (`_database`, 1.2 GB unzipped).
4. Train. Run Python with a clean environment: variables set by another active conda environment (such as `_CONDA_PYTHON_SYSCONFIGDATA_NAME`) can break Python 2.7. `caffeinate` keeps the Mac awake, and `nice` keeps it responsive:
   ```sh
   cd ./train
   env -i PATH=/usr/bin:/bin HOME="$HOME" MPLBACKEND=Agg nice -n 10 caffeinate -i \
     "$(conda info --base)/envs/pnet_env/bin/python" run_me.py
   ```

On an M1 MacBook Air with 8 GB of memory, the default experiment (`run_me.py` as written: one P-NET model, 300 epochs, plus a logistic regression baseline) took 9 minutes and used at most 2.7 GB of memory. Results go to `_logs/p1000/pnet/`. That run's P-NET scored an AUC of 0.927, an AUPRC of 0.879 and an accuracy of 0.838 on the test set.

## Run the visualizations locally

You need Python 3 (only to serve the files) and a browser with WebGL. The data is included, so you don't need the conda environment or the data downloads from the original README.

1. Clone this repository and open a terminal in its top-level folder.
2. Start a local web server:
   ```sh
   python3 -m http.server 8000 --bind 127.0.0.1
   ```
3. Open any of these pages:
   - Layer map: <http://localhost:8000/_plots/layer_map/>
   - Reaction graph: <http://localhost:8000/_plots/reaction_graph/>
   - Dependency graph: <http://localhost:8000/_plots/dependency_graph/>
4. Press `Ctrl+C` in the terminal to stop the server.

Opening the `index.html` files directly doesn't work, because browsers block pages opened that way from loading their data files. You also need an internet connection: the reaction graph loads VivaGraphJS from cdnjs, and both pages load fonts from Google Fonts.

<details>
<summary><b>Regenerate the data (optional)</b></summary>

This needs Python 3 with `pandas` and `networkx`, Node.js, and the original README's data files extracted to `_database`. The first command streams a download of about 210 MB from Reactome. Run everything from the top-level folder:

```sh
# Reactome release 65: extract the tables, then link genes, reactions and pathways
curl -s https://download.reactome.org/65/databases/gk_current.sql.gz | gunzip | python3 analysis/sup/reactome_dump_extract.py reactome65
python3 analysis/sup/reactome_reactions.py reactome65 _database/pathways/Reactome reactions65.json.gz

# Layer map
python3 analysis/sup/export_layer_graph.py _database _plots/layer_map/pnet_graph.json --reactions reactions65.json.gz
python3 analysis/sup/reactome_coverage.py _database _plots/layer_map/pnet_graph.json --out _plots/layer_map/reactome_dropped.json

# Reaction graph
python3 analysis/sup/export_reaction_graph.py reactions65.json.gz _plots/reaction_graph/reaction_graph.json
node analysis/sup/settle_reaction_layout.js _plots/reaction_graph/reaction_graph.json
```

</details>

<br />

---

<a id="original-readme"></a>

<h1 align="center">⬇ ORIGINAL README ⬇</h1>

> [!IMPORTANT]
> **Everything below this line is the original README from [marakeby/pnet_prostate_paper](https://github.com/marakeby/pnet_prostate_paper), unchanged.** "This project", the badges, the contact details and the clone link all refer to the original repository, not this copy.

---

<!--
MIT License

Copyright (c) 2018 Othneil Drew

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
-->

<!--
*** Thanks for checking out the Best-README-Template. If you have a suggestion
*** that would make this better, please fork the repo and create a pull request
*** or simply open an issue with the tag "enhancement".
*** Thanks again! Now go create something AMAZING! :D
***
***
***
*** To avoid retyping too much info. Do a search and replace for the following:
*** marakeby, pnet_prostate_paper, twitter_handle, email, P-NET, project_description
-->



<!-- PROJECT SHIELDS -->
<!--
*** I'm using markdown "reference style" links for readability.
*** Reference links are enclosed in brackets [ ] instead of parentheses ( ).
*** See the bottom of this document for the declaration of the reference variables
*** for contributors-url, forks-url, etc. This is an optional, concise syntax you may use.
*** https://www.markdownguide.org/basic-syntax/#reference-style-links
-->
[![Contributors][contributors-shield]][contributors-url]
[![Forks][forks-shield]][forks-url]
[![Stargazers][stars-shield]][stars-url]
[![Issues][issues-shield]][issues-url]
[![GPL-2.0 License][license-shield]][license-url]
[![LinkedIn][linkedin-shield]][linkedin-url]



<!-- PROJECT LOGO -->
<br />
<p align="center">
  <a href="https://github.com/marakeby/pnet_prostate_paper">
    <img src="_plots/logo.png" alt="Logo" width="80" height="80">
  </a>

<h2 align="center">P-NET</h2>

  <p align="center">
    P-NET, Biologically informed deep neural network for prostate cancer classification and discovery
    <br />
    <br />
    <br />
    <a href="https://htmlpreview.github.io/?https://github.com/marakeby/pnet_prostate_paper/blob/master/_plots/figure3/sankey_full.html">view interactive network architecture</a>
    ·
    ·
  </p>
</p>



<!-- TABLE OF CONTENTS -->
<details open="open">
  <summary><h2 style="display: inline-block">Table of Contents</h2></summary>
  <ol>
    <li>
      <a href="#about-the-project">About The Project</a>
    </li>
    <li>
      <a href="#getting-started">Getting Started</a>
      <ul>
        <li><a href="#prerequisites">Prerequisites</a></li>
        <li><a href="#installation">Installation</a></li>
      </ul>
    </li>
    <li><a href="#usage">Usage</a></li>
    <li><a href="#References">References</a></li>
    <li><a href="#license">License</a></li>
    <li><a href="#contact">Contact</a></li>
    <li><a href="#acknowledgements">Acknowledgements</a></li>
  </ol>
</details>



<!-- ABOUT THE PROJECT -->

## About The Project

<p align="center">
  <a href="https://github.com/marakeby/pnet_prostate_paper">
    <img src="_plots/screenshot.png" alt="Logo" width="900" height="300">
  </a>
  </p>


Biologically informed deep neural network for prostate cancer classification and discovery

<!-- GETTING STARTED -->

## Getting Started

To get a local copy up and running, follow these simple steps

### Prerequisites

* python 2.7, check environments.yml for list of needed packages

### Installation

1. Clone the repo
   ```sh
   git clone https://github.com/marakeby/pnet_prostate_paper.git
   ```
2. Create conda environment
   ```sh
   conda env create --name pnet_env --file=environment.yml
   ```
3. Based on your use, you may need to download one or more of the following

   a. [Data files](https://drive.google.com/uc?id=17nssbdUylkyQY1ebtxsIw5UzTAd0zxWb&export=download) (needed to retrain
   models and generate figures). Extract the files under ```_database``` directory. If you like to store it somewhere
   else, you may need to set the ```DATA_PATH``` variable in ```config_path.py``` accordingly.

   b. [Log files](https://drive.google.com/uc?id=18dJ5fWvJyISROkLRCUMfhsrwZ_iNXSNP&export=download) (needed to
   regenerate paper figures). Extract the files under ```_logs``` directory. If you like to store it somewhere else, you
   may need to set the ```LOG_PATH``` variable in ```config_path.py``` accordingly.

   c. [Plots files](https://drive.google.com/uc?id=1DiZB8qvZqVXs9HyDCF7bCFOr_T1ER7Ku&export=download) (a copy of the
   paper images). Extract the files under ```_plots``` directory. If you like to store it somewhere else, you may need
   to set the ```PLOTS_PATH``` variable in ```config_path.py``` accordingly.

<!-- USAGE EXAMPLES -->

## Usage

1. Activate the created conda environment
   ```sh
   source activate pnet_env
   ```
2. Add the current diretory to PYTHONPATH, e.g.

   ```sh
   export PYTHONPATH=~/pnet_prostate_paper:$PYTHONPATH
   ```

3. To generate all paper figures, run
     ```sh
   cd ./analysis
   python run_it_all.py
   ```

4. To generate individual paper figure run the different files under the 'analysis' directory, e.g.
     ```sh
   cd ./analysis
   python figure_1_d_auc_prc.py
   ```
   For ```Figure3``` , make sure you run ```prepare_data.py``` before running other files
5. To re-train a model from scratch run
   ```sh
   cd ./train
   python run_me.py
   ```
   This will run an experiment 'pnet/onsplit_average_reg_10_tanh_large_testing' which trains a P-NET model on a
   training-testing data split of Armenia et al data set and compare it to a simple logistic regression model. The
   results of the experiment will be stored under ```_logs```in a directory with the same name as the experiment.  
   To run another experiment, you may uncomment one of the lines in the run_me.py to run the corresponding experiment.
   Note that some models especially cross validation experiments may be time consuming.

<!-- LICENSE -->

## License

Distributed under the GPL-2.0 License License. See `LICENSE` for more information.



<!-- CONTACT -->

## Contact

Haitham - [@HMarakeby](https://twitter.com/HMarakeby)

Project Link: [https://github.com/marakeby/pnet_prostate_paper](https://github.com/marakeby/pnet_prostate_paper)


<!-- References -->

## References
* Elmarakeby H, et al. "Biologically informed deep neural network for prostate cancer classification and discovery." Nature. Online September 22, 2021. DOI: 10.1038/s41586-021-03922-4
* Armenia, Joshua, et al. "The long tail of oncogenic drivers in prostate cancer." Nature genetics 50.5 (2018): 645-651.
* Robinson, Dan R., et al. "Integrative clinical genomics of metastatic cancer." Nature 548.7667 (2017): 297-303.
* Fraser, Michael, et al. "Genomic hallmarks of localized, non-indolent prostate cancer." Nature 541.7637 (2017):
  359-364.

<!-- ACKNOWLEDGEMENTS -->

## Acknowledgements
This work was supported in part by the Fund for Innovation in Cancer Informatics, Mark Foundation, Prostate Cancer Foundation, Movember, and the National Cancer Institute at the National Institutes of Health.


<!-- MARKDOWN LINKS & IMAGES -->
<!-- https://www.markdownguide.org/basic-syntax/#reference-style-links -->

[contributors-shield]: https://img.shields.io/github/contributors/marakeby/pnet_prostate_paper.svg?style=for-the-badge

[contributors-url]: https://github.com/marakeby/pnet_prostate_paper/graphs/contributors

[forks-shield]: https://img.shields.io/github/forks/marakeby/pnet_prostate_paper.svg?style=for-the-badge

[forks-url]: https://github.com/marakeby/pnet_prostate_paper/network/members

[stars-shield]: https://img.shields.io/github/stars/marakeby/pnet_prostate_paper.svg?style=for-the-badge

[stars-url]: https://github.com/marakeby/pnet_prostate_paper/stargazers

[issues-shield]: https://img.shields.io/github/issues/marakeby/pnet_prostate_paper.svg?style=for-the-badge

[issues-url]: https://github.com/marakeby/pnet_prostate_paper/issues

[license-shield]: https://img.shields.io/github/license/marakeby/pnet_prostate_paper.svg?style=for-the-badge

[license-url]: https://github.com/marakeby/pnet_prostate_paper/blob/master/LICENSE.txt

[linkedin-shield]: https://img.shields.io/badge/-LinkedIn-black.svg?style=for-the-badge&logo=linkedin&colorB=555

[linkedin-url]: https://linkedin.com/in/haitham-elmarakeby-29030119
