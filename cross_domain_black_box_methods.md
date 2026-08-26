# Recent high-performance methods for expensive black-box optimization

Last updated: 2026-08-18.

This is an `explore`-only source catalog for the Idea agent. It contains recent
2024–2026 work from high-impact venues with strong reported empirical results
and author-released code. These papers are not molecular-optimization baselines,
and the catalog intentionally leaves transfer ideas to the agent.

Performance statements below summarize each paper's reported experiments; they
are not independent reproductions.

## 2026

### Symmetry-Aware Bayesian Optimization via Max Kernels

- **Venue:** ICLR 2026 Poster
- **Domain:** engineering and physical systems with known symmetries
- **Paper:** [OpenReview](https://openreview.net/forum?id=zUbBaWAM1Q)
- **Code:** [abardou/max-kernel](https://github.com/abardou/max-kernel)
- **Approach:** Construct a symmetry-aware kernel from maximum similarity
  between group orbits, project it onto the positive-semidefinite cone, and use
  a Nyström construction for Gaussian-process optimization. The paper reports
  lower optimization regret on wireless-network design, particle packing, and
  synthetic tasks without increasing asymptotic complexity.

### From Sorting Algorithms to Scalable Kernels: Bayesian Optimization in High-Dimensional Permutation Spaces

- **Venue:** ICLR 2026 Poster
- **Domain:** permutation optimization, chip placement, routing, and combinatorial design
- **Paper:** [OpenReview](https://openreview.net/forum?id=7QtKdabBP9)
- **Code:** [XieZikai/MergeBO](https://github.com/XieZikai/MergeBO)
- **Approach:** Turn comparison sorting into a lossless permutation feature
  generator and use merge sort to build a kernel with
  $\Theta(n\log n)$ complexity. MergeBO reports better optimization quality and
  scalability than kernels based on all pairwise comparisons.

## 2025

### BARK: A Fully Bayesian Tree Kernel for Black-box Optimization

- **Venue:** ICML 2025
- **Domain:** engineering spaces mixing continuous, discrete, and categorical variables
- **Paper:** [PMLR](https://proceedings.mlr.press/v267/boyne25a.html)
- **Code:** [TobyBoyne/bark](https://github.com/TobyBoyne/bark)
- **Approach:** Derive a tree-agreement kernel from Bayesian additive regression
  trees and use MCMC to represent uncertainty over both the function and kernel
  structure, followed by global acquisition optimization. The paper reports
  strong results across synthetic and applied mixed-space benchmarks.

### CAMO: Convergence-Aware Multi-Fidelity Bayesian Optimization

- **Venue:** NeurIPS 2025
- **Domain:** scientific computing, numerical simulation, and multi-fidelity engineering
- **Paper:** [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2025/hash/d2875f6d67841b7fe6c9ba55d9a6cab7-Abstract-Conference.html)
- **Code:** [IceLab-X/CAMO](https://github.com/IceLab-X/CAMO)
- **Approach:** Encode how low-fidelity evaluations converge toward high-fidelity
  ones with a linear fidelity differential equation and a closed-form
  non-stationary kernel, then allocate queries with a fidelity-aware acquisition
  rule. The paper reports leading results on most synthetic and real engineering
  benchmarks, including large gains in optimization performance and convergence.

### DesignX: Human-Competitive Algorithm Designer for Black-Box Optimization

- **Venue:** NeurIPS 2025
- **Domain:** automatic algorithm design, AutoML, and UAV path planning
- **Paper:** [NeurIPS](https://papers.nips.cc/paper_files/paper/2025/hash/09e7121c046e0ad54aada522d3e1f967-Abstract-Conference.html)
- **Code:** [MetaEvo/DesignX](https://github.com/MetaEvo/DesignX)
- **Approach:** Train two reinforcement-learning agents over a modular
  evolutionary-algorithm space: one generates algorithm workflows and the other
  adjusts hyperparameters during search. Meta-training on more than ten thousand
  instances yields reported gains over human-designed and learned optimizers on
  several synthetic and real black-box problem families.

### BayeSQP: Bayesian Optimization through Sequential Quadratic Programming

- **Venue:** NeurIPS 2025 Spotlight
- **Domain:** high-dimensional continuous engineering with expensive constraints
- **Paper:** [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2025/hash/564ccf9de3a2a959d3d338889bad9d88-Abstract-Conference.html)
- **Code:** [brunzema/bayesqp](https://github.com/brunzema/bayesqp)
- **Approach:** Build second-order GP surrogates for objectives and constraints,
  propagate uncertainty over values, gradients, and Hessians into a local conic
  subproblem, and use constrained Thompson sampling for line search. The paper
  reports better performance than existing BO methods on several high-dimensional
  constrained benchmarks.

## 2024

### Safe Bayesian Optimization for the Control of High-Dimensional Embodied Systems

- **Venue:** CoRL 2024; published in PMLR 2025
- **Domain:** robotics, musculoskeletal systems, and safe online control
- **Paper:** [PMLR](https://proceedings.mlr.press/v270/wei25b.html)
- **Code:** [yunyuewei/HdSafeBO](https://github.com/yunyuewei/HdSafeBO)
- **Approach:** HdSafeBO compresses control spaces with hundreds or thousands of
  dimensions through an isometric embedding, then performs local optimistic
  exploration under probabilistic safety constraints. It provides safety and
  cumulative-violation bounds and is evaluated on high-dimensional embodied
  control and online human neurostimulation.

### LLAMBO: Large Language Models to Enhance Bayesian Optimization

- **Venue:** ICLR 2024
- **Domain:** AutoML and hyperparameter optimization
- **Paper:** [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2024/file/84b8d9fcb4e262fcd429544697e1e720-Paper-Conference.pdf)
- **Code:** [tennisonliu/llambo](https://github.com/tennisonliu/llambo)
- **Approach:** Encode the task description and optimization history as text and
  use an unfine-tuned LLM for zero-shot initialization, surrogate modeling, and
  candidate sampling. The paper reports strong Bayesmark, proprietary, and
  synthetic HPO performance, particularly early in data-scarce searches.

### MCTS-transfer: Monte Carlo Tree Search based Space Transfer for Black Box Optimization

- **Venue:** NeurIPS 2024
- **Domain:** transfer optimization, hyperparameter tuning, and engineering design
- **Paper:** [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2024/hash/58cd3b02902d79aea4b3b603fb0d0941-Abstract-Conference.html)
- **Code:** [lamda-bbo/mcts-transfer](https://github.com/lamda-bbo/mcts-transfer)
- **Approach:** Use MCTS to repeatedly partition, select, and optimize promising
  target-task subspaces while dynamically reusing information from similar
  historical tasks. It reports superior results to prior space-transfer methods
  on synthetic, real-world, Design-Bench, and HPO benchmarks.

### Practical Bayesian Algorithm Execution via Posterior Sampling

- **Venue:** NeurIPS 2024
- **Domain:** active experimental design, level-set estimation, and top-$k$ identification
- **Paper:** [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2024/file/f3c8bfcc9c2bc13a0f141cb58afc6e5a-Paper-Conference.pdf)
- **Code:** [RaulAstudillo06/PSBAX](https://github.com/RaulAstudillo06/PSBAX)
- **Approach:** PS-BAX samples a function from the posterior, runs an arbitrary
  target algorithm on that function, and queries the maximum-posterior-entropy
  point in the resulting target set. It matches or improves competing methods
  across several algorithm-execution tasks while running substantially faster
  than InfoBAX.

### Cost-aware Bayesian Optimization via the Pandora's Box Gittins Index

- **Venue:** NeurIPS 2024
- **Domain:** resource allocation, hyperparameter tuning, and control with heterogeneous costs
- **Paper:** [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2024/hash/d14c355d5e88cff437a6303d2d716252-Abstract-Conference.html)
- **Code:** [QianJaneXie/PandoraBayesOpt](https://github.com/QianJaneXie/PandoraBayesOpt)
- **Approach:** Connect Bayesian optimization to the Pandora's Box problem from
  economics and reinterpret its Gittins index as a cost-aware acquisition
  function. The method matches or exceeds strong baselines on difficult
  medium- and high-dimensional benchmarks with uniform or heterogeneous costs.

### BOP-Elites: Bayesian Optimisation for Quality-Diversity Search with Black-Box Descriptor Functions

- **Venue:** IEEE Transactions on Evolutionary Computation, 2024
- **Domain:** quality-diversity search, aerodynamic design, and robot design
- **Paper:** [IEEE Xplore](https://ieeexplore.ieee.org/document/10472301)
- **Code:** [kentwar/BOPElites](https://github.com/kentwar/BOPElites)
- **Approach:** Model the objective and behavioral descriptors with separate GPs,
  query by expected joint improvement of elites, and keep a diversity archive
  containing only truly evaluated solutions. The paper reports significantly
  better low-budget performance than surrogate-assisted QD baselines including
  SAIL and SPHEN.

## Use by the Idea agent

Treat these papers as source leads rather than ready-made molecular algorithms.
Read the paper behind any mechanism actually used, reason independently about
transfer, and cite only the sources that support the proposed candidate.
