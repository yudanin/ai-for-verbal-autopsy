# Pipeline cards

One card per pipeline (HARNESS.md §10). A card says what the pipeline is, what question it
answers, how it is selected and trained, what it costs, and how its results must be read. It
moves through three states:

| Status | Meaning |
|---|---|
| `proposed` | Designed, not frozen. Development-fold runs only; no outer-fold or holdout figure is read. |
| `frozen` | Configuration, prompt and hashes recorded; confirmatory runs allowed. The diff from `proposed` is the audit trail of what selection chose. |
| `evaluated` | Results filled in from the stored run, with the run's config hash and fold scheme. |

## The header

The block between the `---` lines is machine-readable YAML. The harness will read it (M6) and
refuse a confirmatory run against a card that is still `proposed`.

| Field | What it holds |
|---|---|
| `card` | The pipeline id, as stored (`P3.2`, `P3.3`) |
| `name` | Its name in the pipelines table |
| `arm` | The arm, with `arm_status: proposed` until decided |
| `role` | `primary` or `secondary`, and whether it can be the H1 comparator |
| `status` | `proposed`, `frozen` or `evaluated` |
| `inputs` | `structured`, `narrative`, or both |
| `trains` | Whether it fits on labels, as `Capabilities.trains` declares |
| `makes_oof` | Whether it makes out-of-fold sets, as `Capabilities.makes_oof` declares |
| `models` | Model id and pinned revision for each |
| `prompt` / `template` | The prompt file or text template, with its hash once frozen |
| `config_hash` | Filled at freeze, one per model where a pipeline runs on several |
| `fold_scheme` | The fold file and its hash |
| `label_space` | The label space id |
| `decisions` | The decision slugs in `docs/decisions.md` the card depends on |

## The body

Purpose · Inputs · Method · Selection · Training and compute · Outputs · Comparisons it serves ·
Limitations · Required sentences · Results.

## Cards

| Card | Status |
|---|---|
| [P3.2](P3.2.md): questionnaire with a prompted LLM | proposed |
| [P3.3](P3.3.md): questionnaire with a LoRA-tuned LLM | proposed |
| [P6.1.1](P6.1.1.md): learned fusion, P3 + P5 on Claude | evaluated (outer folds) |
| [P6.1.2](P6.1.2.md): learned fusion, P3 + P6.2.2 on Claude | evaluated (outer folds) |
| [P6.1.3](P6.1.3.md): learned fusion, P3 + P4.1 + P6.2.2 on Claude | evaluated (outer folds) |
| [P6.1.4](P6.1.4.md): learned fusion, open models | evaluated (outer folds) |
| [P6.1.5](P6.1.5.md): learned fusion, P3 + P5 on Gemma 4 | evaluated (outer folds) |
| [P6.1.6](P6.1.6.md): learned fusion, P3 + P4.1, CPU only (exploratory, outside H1–H5) | evaluated (outer folds) |
| [P6.1.7](P6.1.7.md): learned fusion, P3 + P4.1 + Gemma 4 E2B, CPU only (exploratory, outside H1–H5) | evaluated (outer folds) |
| [P6.3](P6.3.md): fine-tuned data-level fusion | evaluated (outer folds) |
| [P7.1](P7.1.md): conventional + narrative, P1 + P5 on Claude | evaluated (outer folds) |
| [P7.2](P7.2.md): conventional + narrative, P2 + P5 on Claude | evaluated (outer folds) |
| [P7.3](P7.3.md): conventional + narrative, P1 + P5 on Gemma 4 | evaluated (outer folds) |
| [P7.4](P7.4.md): conventional + narrative, P2 + P5 on Gemma 4 | evaluated (outer folds) |

Cards for the other pipelines are owed (milestone M6); their content is in
[pipelines.md](../pipelines.md) and [decisions.md](../decisions.md) until then.
