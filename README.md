# APEX: reasoning-efficient `gpt-oss-20b`

**Public model:** [`preferedev/gpt-oss-apex`](https://huggingface.co/preferedev/gpt-oss-apex)

APEX is an independent research project testing whether a very small offline post-training run can keep high-effort mathematical reasoning accuracy while reducing the reasoning-token tail. The released checkpoint is the validated **fixed strict-shortening** arm: a 50-step offline-GRPO LoRA fine-tune of `unsloth/gpt-oss-20b-BF16`, merged into a full BF16 checkpoint.

This repository is intentionally minimal: it contains the paper, evaluation graphics, headline metrics, paired analyses, and integrity notes. It does **not** contain private planning notes, operational logs, billing detail, large rollout JSONL files, training checkpoints, or the failed first-generation experimental artifacts.

## Headline result

Frozen held-out eval: 871 mathematical problems, one generation seed per item, identical prompts, seeds, parser, and generation settings for candidate and frozen base controls.

| model | accuracy | correct | mean reasoning tokens | mean total output tokens |
|---|---:|---:|---:|---:|
| base low | 67.16% | 585/871 | 757.3 | 935.2 |
| base medium | 85.76% | 747/871 | 4,066.6 | 4,366.6 |
| base high | 89.21% | 777/871 | 16,291.6 | 16,766.4 |
| **APEX fixed strict-shortening** | **91.27%** | **795/871** | **11,279.8** | **11,569.9** |

Versus base high:

- **30.76% fewer mean reasoning tokens**
- **+2.07 accuracy points**
- paired 95% accuracy interval: **+0.11 to +4.02 points**
- paired 95% reasoning-token interval: **−5,697 to −4,328 tokens/item**

![APEX eval hero](paper/figures/apex-eval-hero.png)

## Split behavior

| split | items | accuracy | mean reasoning tokens | length stops | zero finals |
|---|---:|---:|---:|---:|---:|
| test-ID | 500 | 91.60% | 10,673.2 | 9 | 11 |
| fresh | 171 | 80.12% | 23,192.9 | 13 | 15 |
| OOD | 200 | 100.00% | 2,610.7 | 0 | 0 |
| **overall** | **871** | **91.27%** | **11,279.8** | **22** | **26** |

Natural parseable boxed finals: **831/871 = 95.41%**. Length-stop and zero-final rows counted as failures.

![APEX eval benchmark grid](paper/figures/apex-eval-grid.png)

## Method

- base checkpoint: `unsloth/gpt-oss-20b-BF16`, revision `5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e`
- upstream base: `openai/gpt-oss-20b`
- method: offline GRPO-style LoRA post-training, merged to full BF16
- LoRA: rank 16, alpha 32, dropout 0.05, q/k/v/o projections
- schedule: 50 optimizer steps
- cohort: 459 train-only problem groups, 1,778 completions
- objective: correct completions received a fixed strict-shortening advantage by within-group length position; incorrect completions received fixed negative advantage
- Harmony control tokens were protected by the loss mask
- no held-out eval rows were used in training

## Adaptive ablation: clean negative result

A follow-up adaptive-price arm passed its behavioral gate and the same base efficacy bars, but did not beat the fixed arm on the full 871-row eval:

| adaptive − fixed | point estimate | paired 95% interval |
|---|---:|---:|
| accuracy | −0.57 pp | −2.41 to +1.26 pp |
| reasoning tokens | +21.5 tokens/item | −609 to +662 |

The validated gain therefore comes from the corrected fixed strict-shortening recipe, not from the tested adaptive price shaping.

## Repository contents

- `paper/apex-paper.md` — readable research report source
- `paper/apex-paper.pdf` — rendered paper
- `paper/apex-paper.html` — static HTML render
- `paper/main.tex` — LaTeX draft
- `paper/figures/` — evaluation graphics used in the paper and model card
- `results/` — small metrics and paired-analysis JSON files for the frozen control, fixed arm, and adaptive ablation
- `results/integrity.json` — hashes and integrity notes for the larger local/raw evidence files that are intentionally not published here

## Verification and provenance

- fixed run identifier: `fixed-trial-20261205054739`
- adaptive run identifier: `adaptive-trial-20261205091617`
- frozen control run: `eval-lean-20261204-210000`
- fixed eval rows SHA256: `bc7fbf7dab08fa38ac027f7cfb7421c61df1c3babb528534568ef979505e9561`
- Hugging Face model revision checked on 2026-12-08: `751b0b3feb15dee532945e591dc420c145bc711a`
- the live Hugging Face README and both evaluation PNGs byte-match the local upload copies checked on 2026-12-08

## Caveats

- one generation seed per item; not yet multi-seed replication
- fresh-split generalization remains the hard tail
- final formatting is improved but imperfect
- results are specific to the evaluated mathematical distribution and generation settings
- the model still uses much more reasoning than native medium effort
- the historical first-generation APEX/fixed arms collapsed and are not evidence for the released checkpoint

## License

Apache 2.0. This is an independent research fine-tune; it is not affiliated with, endorsed by, or released by OpenAI.
