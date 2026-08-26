# Published algorithms for GuacaMol molecular optimization

Last updated: 2026-07-15. Scope: algorithms evaluated on at least one GuacaMol
**goal-directed** task, with emphasis on methods that can consume a black-box
oracle such as the objectives exposed by `poli`.

Used as an algorithm and novelty boundary for experiments on
`GuacaMolGoalDirectedBenchmark`.

## Scope and comparison warnings

- `poli` exposes 22 oracle problems through a common black-box API. This is not
  itself the original GuacaMol generator/scoring harness.
- "GuacaMol" is used in the literature for two different settings:
  **goal-directed optimization** (the focus here) and **distribution learning**
  from the GuacaMol/ChEMBL dataset. Distribution-only models are listed
  separately and should not be treated as optimizer baselines.
- Results are not automatically comparable. Papers use the original 20-task
  suite, only 5 or 7 selected tasks, or the 23-task PMO extension; budgets range
  from hundreds to tens of thousands of oracle calls.
- For `poli`, prefer methods with an explicit proposal/evaluate/update loop and
  report oracle budget, Top-k, AUC-Top-k, validity, diversity, and wall time.

## Bayesian optimization / latent-space optimization

- **LOL-BO** (2022): `latent-BO` + local trust regions + jointly updated
  autoencoder/deep kernel `[SELFIES-VAE | JT-VAE]`. Strong sample-efficient
  black-box baseline; evaluated on GuacaMol tasks and docking. NeurIPS 2022.
  [Paper](https://papers.nips.cc/paper_files/paper/2022/hash/ded98d28f82342a39f371c013dfb3058-Abstract-Conference.html)
  / [code](https://github.com/nataliemaus/lolbo).
- **Diverse-BO / LOL-BO-D** (2023): `diverse-BO` + latent trust regions
  `[SELFIES-VAE]`. Searches for multiple high-scoring, mutually dissimilar
  molecules; evaluated on Sitagliptin MPO and Valsartan SMARTS. AISTATS 2023.
  [Paper](https://proceedings.mlr.press/v206/maus23a.html).
- **NF-BO** (2025): `latent-BO` + invertible autoregressive normalizing flow
  (SeqFlow) + sparse variational GP + Thompson sampling + token-level adaptive
  candidate sampling `[SELFIES]`. Avoids VAE reconstruction mismatch;
  evaluated on seven GuacaMol tasks under 500, 10K, and 70K additional-oracle
  budgets and on all 23 PMO tasks. ICLR 2025.
  [Paper](https://openreview.net/forum?id=HcpTNM10iV) /
  [code](https://github.com/mlvlab/NFBO).

- **InvBO** (2024): plug-and-play latent-BO module + optimization-based latent inversion + potential-aware trust-region anchor 
    selection + sparse variational GP/deep kernel + Thompson sampling [SELFIES-VAE | GrammarVAE]. Fixes VAE reconstruction-induced 
    latent/data misalignment by finding a latent code that exactly reconstructs each evaluated sample—without extra oracle calls—and 
    selects trust-region anchors using both observed score and predicted optimization potential. Applied to TuRBO-L, LOL-BO, and CoBO; 
    evaluated on seven GuacaMol tasks, DRD3 molecular docking, and arithmetic-expression fitting.
    [Paper](https://arxiv.org/abs/2411.05330)/
    [code]（https://github.com/mlvlab/InvBO）.

## Genetic / evolutionary and iterative self-improvement

- **GEGL** (2020): `genetic-algorithm` + neural generator + imitation learning
  + max-reward priority queues `[SMILES-RNN]`. A genetic expert produces
  improved molecules and the policy imitates them; evaluated on all 20
  GuacaMol goal-directed tasks and led 19/20 at publication. NeurIPS 2020.
  [Paper](https://papers.nips.cc/paper/2020/hash/8ba6c657b03fc7c8dd4dff8e45defcd2-Abstract.html)
  / [code](https://github.com/sungsoo-ahn/genetic-expert-guided-learning).
- **MiCaM + ITA/MSO** (2023): `motif-autoregressive` + iterative target
  augmentation + molecular swarm optimization `[motif-GNN]`. Learns a mined
  motif vocabulary and repeatedly fine-tunes on the best generated molecules;
  reports five GuacaMol goal-directed tasks. ICLR 2023.
  [Paper](https://openreview.net/forum?id=Q_Jexl8-qDi).
- **GP-MoLFormer-Sim + GA** (2026): `genetic-algorithm` + training-free
  contextual similarity guidance `[SMILES-transformer]`. Uses the language
  model's contextual representation to guide decoding toward target molecules,
  then embeds it in a GA; tested on property optimization and rediscovery
  benchmarks with a black-box oracle. AAAI 2026.
  [Paper](https://ojs.aaai.org/index.php/AAAI/article/view/39634).

## Reinforcement learning / multi-agent search

- **MolRL-MGPT** (2023): `reinforcement-learning` + multiple collaborating GPT
  agents `[SMILES-transformer]`. Agents search in different directions to
  improve diversity and are evaluated on GuacaMol plus SARS-CoV-2 targets.
  NeurIPS 2023.
  [Paper](https://papers.nips.cc/paper_files/paper/2023/hash/1737656c4dc65027939e47e4587ce95e-Abstract-Conference.html)
  / [code](https://github.com/HXYfighter/MolRL-MGPT).
- **REINVENT** (2017, recurrent baseline): `policy-gradient` with a prior and
  an augmented-likelihood reward `[SMILES-RNN]`. Predates GuacaMol but is a
  standard goal-directed baseline in GuacaMol/PMO comparisons; easy to adapt
  to any scalar `poli` oracle. Journal of Cheminformatics 2017.
  [Paper](https://jcheminf.biomedcentral.com/articles/10.1186/s13321-017-0235-x).
- **MIMOSA** (2021): `online-learning` + graph neural network + fragment-level
  local edits `[GNN]`. Alternates sampling and online surrogate updates for
  multi-constraint optimization; appears as a fragment/hill-climbing baseline
  in later PMO/GuacaMol evaluations. AAAI 2021.
  [Paper](https://ojs.aaai.org/index.php/AAAI/article/view/16085).

## Retrieval and latent generative optimization

- **RetMol** (2023): `retrieval-augmented-generation` + iterative latent
  optimization `[pretrained-generator]`. Retrieves high-property exemplars and
  combines their latent representations without task-specific fine-tuning;
  evaluated on the seven GuacaMol MPO tasks. ICLR 2023.
  [Paper](https://openreview.net/forum?id=vDFA1tpuLvk).
- **MAGNet** (2025): `hierarchical-graph-VAE` over molecular shapes and motifs
  + latent gradient ascent / molecular swarm optimization
  `[message-passing-GNN]`. Evaluated across GuacaMol goal-directed categories
  against MoLeR and MiCaM. ICLR 2025.
  [Paper](https://openreview.net/forum?id=5FXKgOxmb2).

## Classical baselines still worth implementing

- **Graph GA** (2019): `genetic-algorithm` with graph crossover and mutation
  `[molecular-graph]`. No learned model; very strong and inexpensive GuacaMol
  baseline. [Paper/code](https://github.com/jensengroup/GB_GA).
- **SMILES GA** (2019): `genetic-algorithm` over SMILES mutations
  `[SMILES]`. Simple baseline that exposes how much performance comes from the
  oracle/search loop rather than representation learning. GuacaMol baseline.
- **Graph MCTS** (2019): `monte-carlo-tree-search` over molecular graph edits
  `[molecular-graph]`. Training-free GuacaMol baseline with explicit
  exploration/exploitation.
- **SMILES LSTM hill climbing** (2019): `cross-entropy/hill-climbing` via
  repeated fine-tuning on high-scoring samples `[SMILES-RNN]`. Standard
  GuacaMol baseline and a useful analogue of iterative self-improvement.

The four baselines above are defined and compared in the original GuacaMol
work: [Brown et al., JCIM 2019](https://pubs.acs.org/doi/10.1021/acs.jcim.8b00839).

## Benchmark/evaluation papers (not proposal algorithms)

- **GuacaMol** (2019): defines distribution-learning and 20 goal-directed
  tasks, task-specific scoring functions, and aggregate Top-1/Top-10/Top-100
  scores. JCIM 2019.
  [Paper](https://pubs.acs.org/doi/10.1021/acs.jcim.8b00839) /
  [code](https://github.com/BenevolentAI/guacamol).
- **PMO — Sample Efficiency Matters** (2022): expands/repackages molecular
  objectives and emphasizes fixed oracle budgets and AUC-Top-k rather than only
  terminal best score. This protocol is closer to how `poli` should compare
  optimizers. NeurIPS 2022 Datasets and Benchmarks.
  [Paper](https://openreview.net/forum?id=yCZRdI0Y7G) /
  [code](https://github.com/wenhao-gao/mol_opt).
- **Biases in Evaluation of Molecular Optimization Methods** (2023): analyzes
  evaluation bias and proposes bias-reduction strategies; relevant when
  comparing algorithms with different priors or training data. ICML 2023.
  [Paper](https://proceedings.mlr.press/v202/kajino23a.html).

## Adjacent top-conference methods without verified GuacaMol goal-directed results

These are relevant molecular optimizers, but should not be claimed as direct
GuacaMol goal-directed baselines unless a separate reproduction is run.

- **Molecular Hypergraph Grammar + BO** — grammar-guaranteed validity and
  latent Bayesian optimization. ICML 2019.
  [Paper](https://proceedings.mlr.press/v97/kajino19a.html).
- **ChemBO** — synthesis-aware Bayesian optimization directly over molecular
  graphs. AISTATS 2020.
  [Paper](https://proceedings.mlr.press/v108/korovina20a.html).
- **RationaleRL** — multi-objective generation by composing interpretable
  molecular rationales. ICML 2020.
  [Paper](https://proceedings.mlr.press/v119/jin20b.html).
- **Offline model-based optimization for real-world molecular discovery** —
  offline MBO designed to control extrapolation and proxy error. ICML 2025.
  [Paper](https://proceedings.mlr.press/v267/shin25g.html).

## Excluded: GuacaMol distribution learning only

Do not use these as black-box optimizer baselines without adding an outer
optimization algorithm. They use the GuacaMol dataset and report validity,
uniqueness, novelty, KL divergence, or FCD rather than oracle optimization.

- **GVT (Graph VQ-Transformer)** — graph VQ autoencoder + autoregressive
  Transformer; AAAI 2026.
  [Paper](https://ojs.aaai.org/index.php/AAAI/article/view/40114).
- **FragFM** — fragment-level flow matching; ICLR 2026. Its GuacaMol table is
  distribution-learning, not goal-directed optimization.
- Many graph diffusion/flow generators (e.g. DiGress, Cometh, DeFoG) likewise
  report GuacaMol distribution metrics only.


