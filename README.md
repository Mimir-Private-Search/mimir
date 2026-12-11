# Mímir: A Stateless Private Search Engine
This repository contains all code that was used for the results presented in our paper. (Except the reproduction of 
Tiptoe's and PACMANN's latency times. For those their code was used and run on our hardware, and we provide the logs of 
the results in baseline_benchmarks. This directory also contains python scripts to estimate Tiptoe's optimal 
communication cost, independent of the SEAL implementation.)

The repository combines three major code bases:
1. the Search Accuracy Evaluation pipeline
2. the parameter search and cost/noise analysis pipeline
3. the C++ cryptography implementation with the benchmarking scripts

Each of these topics has it's own section following.

## 1. Evaluate Search Accuracy in MRR for the MS MARCO Dataset

Small disclaimer at the beginning. We were first evaluating the WikiQA dataset, so the whole MS MARCO pipeline is found 
in the folder wikiQA.

Overall there are tree files, that might be used when reconstructing the MRR values:
   - `parameters.py` - this file contains **all** parameters that are relevant to Mimirs search quality. In the file 
      parameter is explained via a comment, including the value Mimir uses for the MS MARCO dataset. Currently all values
      are set to small dummy values, to test the pipeline locally once on a testing subset of 150 documents 
      (`documents_dataset/msmarco-docs-dummy-set-100+50.tsv`), before processing the entire dataset.
   - `local_orchestrator.py` - this script processes the whole evalauation pipeline sequentially. It starts with 
      creating embeddings, then runs PCA reduction and quantization on the embeddings. Next it calculates equal-size 
      clusters from the original float32 embeddings and groups saves all clusters in seperate files. Last, it applies 
      the PCA reduction and the quantization to all clusters. (These stepst are performed this sequantial, because this 
      tool was used to calculate the MRR for each subsequent step, to investigate the influence of those onto search 
      accuracy.) This fiel does not need to be touched, if the pipeline is only run once. If evaluations are rerun on the same dataset, it makes sense to comment out the embedding generation, as this takes a long time and can be reused.
   - `search_quality_parameters.py` - As the variables of Mimir are the number of clusters, the embedding length and 
      the embedding precision, we provide a script that can sweep over a list of values for one of these parameters at 
      once. In the main function of this file. More detailed instructions follow.

Unfortunately, to reproduce all MRR@100 results the number of clusters, embedding length and precision have to be set 
manually one after the other in the parameters.py file, and then the pipeline has to be run.

```python
MimirI
EMBEDDING_MODEL = "sentence-transformers/msmarco-distilbert-base-tas-b"
NUM_CLUSTERS = 45
PCA_MRL_DIMENSION = 192
EMBEDDING_PRECISION = 5

MimirII
EMBEDDING_MODEL = "sentence-transformers/msmarco-distilbert-base-tas-b"
NUM_CLUSTERS = 785
PCA_MRL_DIMENSION = 192
EMBEDDING_PRECISION = 5

MimirIII
EMBEDDING_MODEL = "sentence-transformers/msmarco-distilbert-base-tas-b"
NUM_CLUSTERS = 45
PCA_MRL_DIMENSION = 192
EMBEDDING_PRECISION = 5

MimirIV
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
NUM_CLUSTERS = 24
PCA_MRL_DIMENSION = 256
EMBEDDING_PRECISION = 3

MimirV
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
NUM_CLUSTERS = 785
PCA_MRL_DIMENSION = 256
EMBEDDING_PRECISION = 3
```

### Setup
Create virtual environment (or conda) and install pip requirements:
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Reproduce the MS MARCO search accuracy.

1. `documents_dataset/msmarco-docdev-queries.tsv` and `documents_dataset/msmarco-docdev-qrels` are included in the repository and the pipeline should first be 
tested with the small provided dummy dataset file `documents_dataset/msmarco-docs-dummy-set-100+50.tsv`. So first read on with step 2.
If everything is working, download the MSMARCO dataset file to `documents_dataset/`. 
```bash
cd documents_dataset
wget https://msmarco.z22.web.core.windows.net/msmarcoranking/msmarco-docs.tsv.gz && gunzip msmarco-docs.tsv.gz
# this is already in the repo: wget https://msmarco.z22.web.core.windows.net/msmarcoranking/msmarco-docdev-queries.tsv.gz && gunzip msmarco-docdev-queries.tsv.gz
# this is already in the repo: wget https://msmarco.z22.web.core.windows.net/msmarcoranking/msmarco-docdev-qrels.tsv.gz && gunzip msmarco-docdev-qrels.tsv.gz
```

2. Update the wikiQA/parameters.py file. For the test file, some fitting parameters are already set. The final Mimir 
parameters are added as a comment.

3. Run the embedding processing pipeline. This should only take a few minutes and gives console logs.
```bash
# create all embeddings
python -m wikiQA.local_orchestrator
```
4. To evaluate the MRR for the set parameters you can either run the `benchmark_search_quality` script, or directly 
sweep over multiple benhcmarks wirh `search_quality_parameters.py`.
```bash
# benchmark mrr
python -m wikiQA.benchmark_search_quality all

# the resuts should look like this:
#MSMarco MRR@100 for dot-product search (distilbert): 0.6483
#MSMarco MRR@100 for cosine-similarity search (distilbert): 0.5594
#MSMarco MRR@100 for dot-product search (distilbert, 192-PCA-reduced): 0.5151
#MSMarco MRR@100 for dot-product search (distilbert, 192-PCA-reduced, embedding 5 bits): 0.5994
#MSMarco MRR@100 for dot-product search (distilbert, sup2-sub40-multi0-clustering, 2550 cluster elements, 2550.0 average cluster element, 0.0-avg-size-waste): 0.3353
#MSMarco MRR@100 for dot-product search (distilbert, sup2-sub40-multi0-clustering, 2550 cluster elements, 2550.0 average cluster element, 0.0-avg-size-waste, 192-PCA-reduced): 0.2910
#MSMarco MRR@100 for dot-product search (distilbert, sup2-sub40-multi0-clustering, 2550 cluster elements, 2550.0 average cluster element, 0.0-avg-size-waste, 192-PCA-reduced, embedding 5 bits): 0.3268
```
To run `search_quality_parameters`script to find best cluster number, best embedding length or best precision:
   - Update the search interval in the file. (More details on this in the file.)
   - To save time you can comment the functions in the local orchestrator, that are not needed.
```bash
# iterate over different parameters (see note below)
python -m wikiQA.search_quality_parameters
```

6. The time estimates for all tasks on my (comparatively powerful with GPU) server were roughly:
prepare_dataset ~ 30 min
create_embeddings (GPU) ~ 6 hours
pca_reduction ~ 5 min
clustering ~ 1 hour
pca_on_clusters ~ 2min
benchmark_search_quality ~ 5min


## 2. Parameter Search & Cost/Noise Analysis

This covers finding concrete crypto parameters (`n`, `q`, `sigma`, `B_ks`, `B_prime`,
`r`, `C`) that hit a target security level while staying under a decryption-failure-rate
(DFR) bound, plus the cost and noise math the search is built on. It's independent of
`toy_workflow/` above.

### Modules
- `utils.py` -- shared math/formatting helpers (exact bit-size formatting, CRT/prime
  decomposition, the DFR formula) used by everything below.
- `cost_analysis/cost_functions.py` -- communication and computation cost formulas.
- `noise_analysis/noise_var_functions.py` -- noise-growth formulas that feed the DFR bound.
- `param_search/search_core.py` -- the search itself as pure functions: no CLI, no
  globals, no file writing, no printing. Picks `(r, B_RGSW, B_RLWE)` at a given `q`,
  shrinks `q` to the smallest prime that still satisfies the DFR limit, computes every
  cost, and selects the cheapest candidate. Every script below is a thin wrapper around
  it, so they cannot drift apart.
- `param_search/security_search.py` -- precomputes the secure `(n, q, sigma)` tuples the
  search starts from, using the [lattice-estimator](lattice_estimator/).
- `param_search/find_precise_q.py` -- runs the search for one config and writes one
  result JSON per parameter set.
- `param_search/run_pipeline.py` -- `find_precise_q` plus the xlsx table, the Pareto
  plot, and a ready-to-paste LaTeX table row for the winning set.
- `param_search/find_best_c.py` -- the cluster count `C` minimizing online
  communication for one database size, searched exhaustively over `[1, C_sat]`.
- `param_search/comm_vs_c.py` -- online communication at each `C` in a given list, as
  pgfplots coordinates.
- `param_search/sweep_N.py` -- the best `C` and its cost for each database size in a list.
- `param_search/compare_params.py` -- aggregates a results folder into the xlsx table
  and the trade-off plot.

### Units
All communication sizes use **binary prefixes**: 1 KiB = 1024 B, 1 MiB = 1024 KiB.
Scripts print MiB by default; pass `--unit KiB` for KiB. (Earlier versions labelled
these values KB/MB/GB while dividing by 1024 -- the numbers were right, the labels
weren't.)

### Shared flags
Most scripts accept the same selection filters:

| Flag | Effect |
|---|---|
| `--n 2048` / `--n 4096` | only consider parameter sets at that lattice dimension |
| `--q-62bit` | only consider parameter sets whose final `q` is below 2^62 |
| `--unit MiB` / `--unit KiB` | unit for printed and tabulated sizes (default MiB) |
| `--dfr-limit` | DFR bound (default 2^-40) |
| `--lambda-min` | target security level (default 128) |
| `--N` | database size (default 3213835, MS MARCO) |

In `run_pipeline.py`, `--n` and `--q-62bit` affect only which set is picked as the
winner for the console output; the xlsx table always lists every parameter set.

### Two Python environments
Only the lattice-estimator needs `sage -python`; everything else runs under plain
`python3` (pandas/matplotlib/openpyxl for the table and plot).

| Needs `sage -python` | Needs plain `python3` |
|---|---|
| `security_search.py` | everything else |
| `find_precise_q.py` *only with* `--exact-security` | |

`run_pipeline.py` runs under plain Python and spawns `find_precise_q.py` through
`sage -python`, so you never invoke sage yourself for it. `--exact-security` is a
`find_precise_q.py` flag -- pass it when running that script directly.

### Usage
1. **Precompute secure `(n, q, sigma)` tuples** for a target security level:
   ```bash
   sage -python -m param_search.security_search [--lambda-min 128] [--n-values 2048,4096] [--q-bits 53,65]
   ```
   Writes into `param_search/secureparams<LAMBDA_min>/`. Expensive, but every result is
   cached in `param_search/security_levels/`, so re-running is cheap.

2. **Find the best cluster count** for one database size -- searches every `C` in
   `[1, C_sat]` and reports the winner with its full parameter set (about a minute for
   MS MARCO):
   ```bash
   python3 -m param_search.find_best_c --l 384 --rho 3 [--n 2048] [--q-62bit] [--print-curve]
   ```

3. **Communication cost per cluster count**, for a list of `C` values -- the data behind
   the cost-vs-`C` plot. `--save-json` also stores the winning parameter set per `C`:
   ```bash
   python3 -m param_search.comm_vs_c --l 384 --rho 3 [--c-values 1,2,5,45,785] [--unit KiB] [--save-json]
   ```

4. **Run the full search** for one `(l, rho, C)` config -- writes the result JSONs and
   the xlsx table, selects the best candidate, and prints a LaTeX table row:
   ```bash
   python3 -m param_search.run_pipeline --l 384 --rho 3 [--c 785] [--n 4096] [--q-62bit] [--unit KiB]
   ```

5. **Sweep over database sizes**, finding the best `C` at each (or pinning one with
   `--c`), e.g. for a communication-vs-database-size plot:
   ```bash
   python3 -m param_search.sweep_N --l 384 --rho 3 [--n-values 100,1000,10000] [--c 785]
   ```

6. **Re-aggregate an existing results folder** (xlsx + Pareto trade-off plot) without
   rerunning the search:
   ```bash
   cd param_search && python3 compare_params.py l=384_rho=3_c=785 [--unit KiB]
   ```

`results/`, `secureparams<LAMBDA_min>/`, and `security_levels/` under `param_search/`
are all generated/cached and gitignored -- don't expect them after a fresh clone, and
don't hand-edit them.

## 3. Mimir C++ Implementation and Benchmarks

The cryptographic implementation of Mimir is found in the `directory mimir-cpp/`, and uses the dependency `fhe-deck-core/`. For the README, I refer to the README in mimir-cpp/README.md (`cat mimir-cpp/README.md`).

## Appendix: Some notes that are not relevant for the reviewer
This is code, that was developed during the design of Mimir. Either to evaluate tools, that finally were not used, or 
they were proof of concept implementations for better understanding of the homomorphic encryption machinery.

### Comparing different embedding models
The script will return a table with the proberties of the models listed in `MODELS` and the search accuracy in terms of 
mrr@100 for the MS MARCO dataset specified in the top of the script. To double-check, the mrr without MRL truncation 
must be identical as the mrr, that is calculated with my pipeline, as long as the same model, and the same dataset are 
provided.

Note: For google's model Gemma, one needs to accept terms of condition with your huggingface account, create a API 
token, and then log into the account before running the script:
```bash
pip install -U huggingface_hub
hf auth login --token <TOKEN>
```

Then run the script:
Run 
```bash
python -m wikiQA.model_benchmark
```

### Search Protocol - Sage Toy Implementation of Mimir's cryptography
This includes only the files in the directory toy_workflow.
This code runs all cryptographic ciphertexts switching tricks with sage. 
This is a small dummy demo, which is easily understandable in comparison to the optimized C++ implementations, 
especially for people who do not know C++.
But overall it implements all ideas combined in Mimir, except the RLWE*databse multiplications via NTT. Here sage does 
normal polynomial multiplications, which explains, why this code runs ages for even small paramters.

#### Setup
You need Sage ;-D. Please update, if you notice that something is missing. TODO update requirement file etc.
I am using a conda sage environment (v 10.6) with Python 3.12.11.

#### Files

1. First set parameters in toy_workflow/parameters.py. Only some parameters can not be set yet, but have to be calculated.
These are:
   - PLAINTEXT_MODULUS
   - TODO the crypto params

2. Then calculate the missing parameters by running parameter_calculation.py. 
    ```bash
   sage -python -m toy_workflow.parameter_calculation
    ```
    Fill the results into parameters.py

3. Then run the protocol main, which will do an embedding call onto the embedding database with unencrypted queries
   ```bash
   sage -python -m toy_workflow.toy_protocol
   ```
   
4. The file crypto.py contains all cryptographic primitives that are used for the LWE to RLWE switching. (TODO RGSW is missing)
   To run all cryptographic building blocks, run cryptographic_protocol_steps.py
   ```bash
    sage -python -m toy_workflow.cryptographic_protocol_steps
   ```
   
5. The file plaintext_simulations.py calculates the distribution of the scalars that we retrive during the scoring calculations, and verifies the result against simulated samples
   ```bash
       sage -python -m toy_workflow.plaintext_simulations
   ```
   
6. The file error_simulations.py calculates the Distributions of the error, and verifies if the theoretic calculations 
match our simulation results.
Here I go through, step by step, putting the distribution of all crypto building blocks together, until we gat the error
distribution of the resulting RLWE cts. At the end we will have the error distribution of the RLWE encrypted scorings of
each cluster. The RGSW part will then follow.
Another goal is this file will contain functions, that we can then include into `2. Calculate Missing Parameters` that 
will then output the required crypto parameters for our database.
   ```bash
    sage -python -m toy_workflow.error_simulations
   ```

7. The file protocol_run.py runs the whole encrypted protocol. It contains a setup phase, where the client and the 
server perform and distribute the shared one-time data. Then it runs an encrypted embedding query, and decrypts and 
reconstructs the response.
Missing is still:
   - The real embedding db
   - The pca and embedding models
   ```bash
   sage -python -m toy_workflow.protocol_run    
   ```
   
### Notes for our servers:
Run with screen, nice, and krenew, and write console output to logfile:
```bash
mkdir logs
screen -L -Logfile logs/04_08_create_embeddings_for_all_docs
```
In the new screen run
```bash
source venv/bin/activate
krenew -- nice -n19 python -m wikiQA.local_orchestrator
```

