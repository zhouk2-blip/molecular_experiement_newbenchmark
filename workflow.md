# Implementation Workflow

Use this workflow in both Draft modes:

- `plan` input: the fixed pair and method tags from `idea`, plus the supplied
  policy decision. Use sections 1–7 as a design checklist, then return the exact
  intent JSON required by `.claude/agents/draft.md`. Do not implement or run the
  Candidate.
- `apply` input: the same fixed pair and method tags, plus the policy-bound
  Research Intent. Follow all sections and write `optimize.py` as required by
  `.claude/agents/draft.md`.

In `plan`, choose only implementation choices left open by the fixed pair and
policy constraints. In `apply`, treat the bound intent as the answer to those
design choices: preserve the optimization paradigm, representation/proposal
mechanism, hard method selector, hypothesis, and change tags, and fill only
lower-level implementation details that the intent leaves open.

## 1. Understand the idea

- What is the optimization paradigm?
- What is the molecular representation/proposal mechanism?
- What is the hypothesis?
- Which method tags or selector constraints are fixed?
- How should observed scores improve future proposals?
- Which components are fixed?
- Which implementation choices remain open?

## 2. Process observed scores

Choose only if required by the approach:

- raw scores;
- normalization;
- rank transformation;
- robust scaling;
- another justified transformation;
- none.

Use observations from the current task only.

## 3. Generate candidate molecules

- Where do candidate molecules come from?
- Is a learned generative model actually needed?
- How are observed high-scoring molecules used?
- How are exploration, validity, and diversity maintained?

Possible proposal mechanisms include:

- diffusion;
- flow matching;
- corpus retrieval or pool sampling when the fixed method calls for it;
- another mechanism specified by `idea`.

Prefer method-native search or generation over a generic ranked corpus pool
unless retrieval or pool sampling is part of the fixed approach.

## 4. Implement the surrogate

- Which molecular representation does it use?
- Is it appropriate for only 10 initial observations?
- Can it rank candidates accurately enough?
- Does it provide meaningful uncertainty?
- How often is it updated?

Possible choices include:

- Gaussian process;
- random forest or tree ensemble;
- Bayesian linear model;
- neural ensemble;
- another model specified by `idea`.


## 5. Implement acquisition

- Which acquisition function is implied by the idea?
- Does it match the surrogate's uncertainty?
- How does it balance exploration and exploitation?
- How does it support a diverse batch of exactly 10 proposals?

Possible choices:

- predicted score;
- expected improvement;
- UCB;
- Thompson sampling;
- uncertainty sampling;
- guided generation;
- another mechanism specified by `idea`.

## 6. Optimize the acquisition

If an acquisition function is used, decide how high-acquisition molecules are
found:

- rank a generated candidate pool when compatible with the fixed method;
- search latent space;
- perform molecular edits;
- guide the generator;
- use another procedure specified by `idea`.

Do not replace the fixed proposal mechanism or the fixed batch size of 10.

## 7. Close the feedback loop

- How soon can the method learn from the 10 initial observations?
- When are the surrogate, proposal distribution, or search state updated?
- Does the update schedule use each fixed batch of 10 effectively?
- Can the implementation finish 290 accepted proposals within the task limit?
- Are fallbacks valid, unique, bounded, and faithful to the fixed method?
- Does every `suggest` message contain exactly 10 proposals?

## 8. Verify the implementation

- Does `prepare` use only the unlabeled corpus and publish reusable state?
- Does `run` restart cleanly for each Objective and use only that Objective's
  observations?
- Are stdout, stderr, seeding, device use, and the JSONL protocol consistent
  with `contract.md`?
- Does every nontrivial component directly support the bound hypothesis?
