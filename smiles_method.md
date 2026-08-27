# algorithms for GuacaMol/PMO molecular optimization

Last updated: 2026-08-26. Scope: goal-directed molecular optimizers whose
**published oracle budget is within about one order of magnitude of this
Campaign's**. This Campaign gives each objective 300 oracle calls — 10 initial
molecules plus 290 accepted proposals — so entries here report at roughly
100–10,000 calls.

## Protocol-matched: designed for a budget like ours

- **COWBOYS** (2025): `latent-BO` + decoupled VAE/GP surrogate + preconditioned
  Crank-Nicolson MCMC sampling `[SELFIES-VAE]`. Trains the VAE and the GP
  separately and combines them by a Bayesian update, so the GP lives in
  structure space with a Tanimoto kernel and never in the latent space, and
  latent-geometry misalignment cannot hurt it; candidates are drawn by MCMC
  from the VAE prior tilted toward high-GP regions, with no VAE fine-tuning and
  no trust region. **Budget: "All algorithms start from an initial design of 10
  molecules and run for 300 BO steps with a batch size of B = 1" on the
  poli/PMO 25-oracle suite — this Campaign's protocol exactly**; a second
  setting uses 100 initial molecules and 100 steps at B=5, and the paper states
  it cannot run 80,000-evaluation settings. ICML 2025.
  [Paper](https://proceedings.mlr.press/v267/moss25a.html) /
  [code](https://github.com/henrymoss/ROTLSC).

## Latent-space Bayesian optimization at small budget

- **InvBO** (2024): `latent-BO` + decoder inversion + potential-aware
  trust-region anchors `[SELFIES-VAE]`. A plug-and-play module for TuRBO-L,
  LOL-BO, CoBO, LS-BO, W-LBO and PG-LBO that gradient-optimizes the latent code
  until the decoder exactly reconstructs each evaluated molecule, removing
  encoder/decoder misalignment with zero extra oracle calls, unlike the
  recentering it replaces. **Budget: GuacaMol small-budget setting is 100
  initial points + 500 oracle calls, with Table 1 columns at 100 / 300 / 500;
  DRD3 is 100 observed + 3,000 max calls.** Its large setting (10,000 + 70,000)
  is excluded below. NeurIPS 2024.
  [Paper](https://arxiv.org/abs/2411.05330) /
  [code](https://github.com/mlvlab/InvBO).
- **NF-BO** (2025), published as *Latent Bayesian Optimization via
  Autoregressive Normalizing Flows*: `latent-BO` + autoregressive normalizing
  flow (SeqFlow) + sparse variational GP + token-importance-adaptive candidate
  sampling `[SELFIES]`. Replaces the VAE with a bijective token-latent map and
  exact left-inverse decoding, eliminating the reconstruction gap outright
  (measured mismatch ratio 0.000 against 0.50–0.63 for a VAE baseline).
  **Budget: three settings of (initial points, additional calls) — (100, 500),
  (10,000, 10,000), (10,000, 70,000); PMO uses 1,000 initial + 9,000
  additional.** Only (100, 500) is in our regime. ICLR 2025.
  [Paper](https://arxiv.org/abs/2504.14889) /
  [code](https://github.com/mlvlab/NFBO).
- **PG-LBO** (2024): `latent-BO` + pseudo-labeling of unlabelled latents +
  GP-guided VAE training `[VAE]`. Uses unlabelled data and the GP's own signal
  to shape the latent space instead of spending oracle calls on it.
  **Budget: 500 evaluations.** Evaluated on topology, arithmetic expressions
  and penalized logP — **not** GuacaMol MPO — so borrow the mechanism, not the
  numbers. AAAI 2024.
  [Paper](https://ojs.aaai.org/index.php/AAAI/article/view/29018).


## Reinforcement learning with replay and pre-oracle pruning

- **Beam Enumeration** (2024): `beam-enumeration` + substructure
  self-conditioning + pre-oracle pruning `[SMILES-RNN]`. Enumerates the most
  probable sub-sequences from the language model, mines recurring substructures,
  and filters the sampled batch to molecules containing them *before* any oracle
  call is spent; introduces an explicit Oracle Burden metric. **Budget:
  5,000-call experiments, with the abstract reporting hits "with only 2,000
  oracle calls" and "in some cases, even under 1,000".** ICLR 2024.
  [Paper](https://arxiv.org/abs/2309.13957) /
  [code](https://github.com/schwallergroup/augmented_memory).
- **Saturn** (2026): `experience-replay` + memory manipulation + Mamba
  state-space backbone `[SMILES-Mamba]`. Replays each scored batch many times
  against SMILES-randomization variants of the same molecules, so one oracle
  call drives many gradient updates, with a recurrent backbone that exploits the
  repeated signal. **Budget: 1,000 oracle calls for the main experiments; 3,000
  for the GEAM comparison.** *Nature Machine Intelligence* 2026.
  [Paper](https://arxiv.org/abs/2405.17066) /
  [code](https://github.com/schwallergroup/saturn).
- **Augmented Hill-Climb** (2022): `hill-climbing` + top-k batch filtering +
  augmented likelihood `[SMILES-RNN]`. Updates the policy only on the top-k
  fraction of each batch, concentrating gradient signal on high-reward molecules
  instead of diluting it across the batch. **Budget: 6,400 samples for the
  headline DRD2 result, reported as 45.5x fewer than REINVENT needed for the
  same thresholds**; a second experiment runs 500 RL updates and exceeds our
  range. *Journal of Cheminformatics* 2022; the `smiles_ahc` PMO baseline.
  [Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC9531503/) /
  [code](https://github.com/MorganCThomas/SMILES-RNN).
- **Augmented Memory** (2024): `policy-gradient` + experience replay + SMILES
  randomization `[SMILES-RNN]`. The mechanism Saturn and Beam Enumeration both
  build on, and the origin of replaying one oracle call into several updates.
  **Budget: 5,000 (materials), 6,144 (aripiprazole similarity), 9,600 (DRD2),
  10,000 (PMO) — the top of our range, not a low-budget method.** *JACS Au*
  2024; ships as `smiles_aug_mem` in `mol_opt`.
  [Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11200228/) /
  [code](https://github.com/schwallergroup/augmented_memory).

## Genetic / evolutionary and hybrid search

- **Genetic GFN** (2024): `GFlowNet` + trajectory balance + graph
  crossover/mutation + rank-based replay `[SMILES-RNN]`. Alternates a Graph-GA
  phase over the policy's own samples with GFlowNet training on the refined
  offspring, so the GA supplies off-policy high-reward proposals while the
  GFlowNet's diversity prevents population collapse. **Budget: PMO at 10,000
  calls; Appendix E's multi-objective experiments "limit the reward calls to
  1000".** Best PMO result at 10,000 (16.213, best on 14/23) but 11.559 at
  PMO-1K, so most of its margin is a large-budget effect. NeurIPS 2024.
  [Paper](https://arxiv.org/abs/2402.05961) /
  [code](https://github.com/hyeonahkimm/genetic_gfn).
- **Mol GA** (2023): `graph-crossover` + quantile parent sampling + greedy
  survivor selection + **5 offspring per iteration** `[molecular-graph]`. The
  small offspring count is what makes it sample-efficient — roughly 2,000
  generations fit inside the budget. **Budget: 10,000 evaluations on PMO.**
  No refereed venue confirmed; a standard reference GA baseline.
  [Paper](https://arxiv.org/abs/2310.09267) /
  [code](https://pypi.org/project/mol-ga/).
- **Graph GA** (2019): `genetic-algorithm` with graph crossover and mutation,
  model-free `[molecular-graph]`. Chemically-valid crossover at ring/non-ring
  bonds; every oracle call goes straight into selection pressure with no model
  to warm up. **Budget: 10,000 under the PMO protocol; the original paper states
  none.** *Chemical Science* 2019; its operators underpin Mol GA, Genetic GFN,
  f-RAG and MolLEO. [code](https://github.com/wenhao-gao/mol_opt).
- **REINVENT** (2017): `policy-gradient` + augmented likelihood + prior
  regularization `[SMILES-RNN]`. **Budget: 10,000 under the PMO protocol; the
  original paper states none.** PMO's headline finding is that most later
  methods fail to beat it at a limited budget. *Journal of Cheminformatics*
  2017. [code](https://github.com/wenhao-gao/mol_opt).

## Fragment, retrieval and diffusion construction

- **GenMol** (2025): `discrete-diffusion` + fragment remasking + molecular
  context guidance `[SAFE-SMILES]`. Masked discrete diffusion over SAFE
  sequences, optimized by remasking fragments rather than resampling whole
  molecules. **Budget: PMO at 10,000; lead optimization at 10 iterations x 100
  generations = 1,000 per seed.** Highest verified PMO score in this file:
  18.362 sum AUC-Top-10, best on 19/23 tasks. ICML 2025.
  [Paper](https://proceedings.mlr.press/v267/lee25o.html) /
  [code](https://github.com/NVIDIA-BioNeMo/genmol).
- **GEAM** (2024): `fragment-based` + soft actor-critic assembly + graph
  information bottleneck + genetic mutation `[molecular-graph/fragments]`. FGIB
  extracts goal-aware fragments on the fly, SAC assembles them, a GA mutates the
  result and feeds novel fragments back — the dynamically learned vocabulary is
  what cuts oracle calls. **Budget: 3,000 generated molecules for docking; its
  PMO budget is inherited by citation and UNVERIFIED.** Also reports a 7-task
  PMO MPO subset including zaleplon and sitagliptin, close to this Campaign's
  task set. ICML 2024. [Paper](https://arxiv.org/abs/2310.00841) /
  [code](https://github.com/SeulLee05/GEAM).
- **f-RAG** (2024): `fragment-retrieval` + hard/soft fragment injection + graph
  crossover/mutation `[SAFE-SMILES]`. Hard fragments are inserted as building
  blocks and soft fragments steer generation of the remainder, both drawn from a
  dynamically updated vocabulary, redirecting a pretrained SAFE-GPT by retrieval
  instead of oracle-hungry fine-tuning. **Budget: PMO at 10,000; 3,000 generated
  molecules for docking.** PMO sum AUC-Top-10 16.928. NeurIPS 2024.
  [Paper](https://arxiv.org/abs/2411.12078) /
  [code](https://github.com/NVlabs/f-RAG).

## Surrogate pre-screening at this Campaign's budget

- **MolLIBRA** (2026) **[preprint]**: `graph-crossover` + GP surrogate ensemble
  over six fingerprints + zero-shot text-molecule critic + pre-oracle screening
  `[molecular-graph + fingerprints]`. Genetic proposals are filtered by the
  multi-fingerprint GP ensemble and a CLAMP text-molecule critic before any
  oracle call is spent. **Budget: PMO-1K at N=1,000, plus a PMO-300 ablation at
  N=300 — the only entry here evaluated at this Campaign's exact call budget.**
  Reports 14.208 at PMO-1K against Genetic GFN 11.559 and Graph GA 10.901.
  arXiv:2602.07002. [Paper](https://arxiv.org/html/2602.07002v1).
- **SEGO** (2026) **[preprint]**: `policy-gradient` + deep-kernel GP over
  language-model embeddings + Bayesian-optimization outer loop `[SMILES-LM]`. A
  surrogate-guided inner loop builds a targeted library so real calls are spent
  only on selected candidates. **Budget: 100 oracle calls, against PMO-1K
  baselines at 1,000.** Read its table carefully — its headline column is top-1
  while the baselines it quotes are top-10, and those baselines were copied from
  LICO rather than re-run. arXiv:2607.12488.
  [Paper](https://arxiv.org/abs/2607.12488) /
  [code](https://github.com/schwallergroup/sego).

## Benchmark/protocol papers (not proposal algorithms)

- **PMO — Sample Efficiency Matters** (2022): 23 tasks, fixed oracle budget, and
  AUC-Top-k rather than terminal best score. The protocol every entry above is
  measured against. NeurIPS 2022 Datasets and Benchmarks.
  [Paper](https://openreview.net/forum?id=yCZRdI0Y7G) /
  [code](https://github.com/wenhao-gao/mol_opt).
- **LICO** (2025): `in-context-LLM-surrogate` over a frozen base LLM with
  separate embedding and prediction heads `[SMILES-LM]`. Trained on intrinsic
  and synthetic functions so it generalizes to unseen properties by prompting;
  it also **defines `PMO-1K`**, the 23-task suite cut to 1,000 oracle calls, and
  publishes the baseline table everyone else quotes at that budget. ICLR 2025.
  [Paper](https://arxiv.org/abs/2406.18851).
- **PMO-300** — the N=300 ablation at this Campaign's exact budget, defined in
  MolLIBRA above. No standalone paper.

## Excluded on budget

Capable methods whose published results depend on budgets one to four orders of
magnitude above ours. Do not transplant a mechanism from one of these without
arguing why it still activates within 300 calls.

- **CoBO** — 10,000 initial + **70,000** calls on GuacaMol; the origin of the
  70k convention that later latent-BO papers inherit. NeurIPS 2023.
- **LOL-BO** — budget never stated in prose; figure axes ~80k–130k, README
  120,000, code default 200,000 (all DERIVED), and it initializes from 10,000
  labelled molecules. NeurIPS 2022.
- **InvBO / NF-BO large settings** — 10,000 initial + 70,000 calls. Their
  100 + 500 settings are accepted above; these are not.
  NeurIPS 2024 / ICLR 2025.
- **EULBO / AABO** — "80000 total function evaluations for each molecule
  optimization task". NeurIPS 2024.
- **RetMol** — 1,000 iterations x 50 molecules = **50,000** predictor calls, and
  296,000 generated for the multi-objective task. ICLR 2023.
- **MolRL-MGPT** — 5,000 iterations x 4 agents x 256 batch ≈ **5.12M** per task,
  with no budget cap. NeurIPS 2023.
- **GEGL** — ~1.6M molecules for penalized logP and ~32M across the GuacaMol
  suite, no cap. NeurIPS 2020.
- **SynFlowNet** — **300,000**; its 10,000-call appendix run covers only 2 PMO
  tasks and loses to REINVENT on both. ICLR 2025.
- **RGFN** — ~400,000 (DERIVED — the paper never states a budget).
  NeurIPS 2024.
- **Mol-AIR** — ~192,000 (DERIVED — 3,000 iterations x 64 molecules), no cap.
  *JCIM* 2025.
- **MolPAL AmpC setting** — ~2.39M calls on the 100M library. Its
  10,540-molecule setting is accepted above. *Chemical Science* 2021.
- **SynGA docking** — 16,000 for docking; its PMO setting at 10,000 is in
  range. Preprint.
- **AMORTIX scaffold decoration** — ~50,000 as an amortized training budget.
  Preprint.


