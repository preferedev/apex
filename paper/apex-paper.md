# APEX: Low-Cost Offline GRPO for Token-Efficient Mathematical Reasoning

**Abdullah Mehdi (@preferedev)**

December 5, 2026

Technical report. Model: [preferedev/gpt-oss-apex](https://huggingface.co/preferedev/gpt-oss-apex)

## Abstract

Large reasoning models often improve accuracy by generating very long chains of thought, but the resulting token tail is expensive at inference time. We ask whether a small, strictly controlled offline reinforcement-learning run can shorten that tail without sacrificing mathematical accuracy. Starting from `gpt-oss-20b`, we train a rank-16 LoRA adapter for only 50 optimizer steps using offline group-relative policy optimization over previously generated high-effort completions. Correct completions within each problem group are ordered by reasoning length; incorrect completions receive a fixed negative advantage, and Harmony control tokens are excluded from negative updates. On a frozen 871-problem evaluation, the merged checkpoint, `gpt-oss-apex`, reaches **91.27% accuracy** versus **89.21%** for the unchanged high-effort base model, while reducing mean reasoning tokens from **16,291.6** to **11,279.8** per problem: a **30.76% reduction** with a paired accuracy improvement of **+2.07 percentage points** (95% item-bootstrap interval +0.11 to +4.02 pp). A problem-adaptive variant passes the same gates but does not improve over the fixed objective. The result is promising but preliminary: evaluation uses one generation seed per item, formatting failures remain nonzero, and fresh contest problems remain the hard tail.

## 1. Introduction

Test-time scaling has made explicit reasoning a practical capability of open-weight language models, but it has also shifted cost from training to inference. Long reasoning traces consume latency, memory bandwidth, and serving budget. This cost is especially visible in mathematical problem solving, where a model may spend tens of thousands of tokens exploring, checking, and re-checking a solution even when a much shorter correct trace exists.

The central question of this report is narrow: **can preference among already-generated correct traces teach a reasoning model to use fewer reasoning tokens without giving up accuracy?** Rather than imposing a hard output budget, we use offline group-relative optimization. For each training problem, the learner sees several completions to the same prompt. Correct completions are ranked by reasoning length, so shorter verified solutions are preferred over longer verified solutions. Incorrect completions remain below all correct completions.

The experiment is intentionally small. Training uses a 459-group export, reduced by the trainer's holdback to 413 fit groups, and runs for only 50 optimizer steps. Evaluation is comparatively strict: 871 held-out problems, frozen base-model controls at low/medium/high effort, identical prompts and generation settings, paired item-bootstrap intervals, and predeclared behavioral gates.

The resulting fixed-objective checkpoint improves the accuracy-token frontier of the base model. It does not merely trade accuracy for brevity: it is both more accurate and substantially shorter than high-effort base. An adaptive price-shaping variant does not improve further, providing a useful negative ablation.

## 2. Related work

Chain-of-thought prompting established that explicit intermediate steps can improve multi-step reasoning [8]. More recent reasoning systems scale inference compute much further. OpenAI's o1 popularized long-form deliberative reasoning, while DeepSeek-R1 showed that reinforcement learning with verifiable rewards can incentivize reasoning behavior in open models [6]. The `gpt-oss` family provides open-weight reasoning models with adjustable effort and a Harmony response format [5].

Group Relative Policy Optimization (GRPO) removes the learned value critic used in Proximal Policy Optimization and instead estimates baselines from groups of samples [3,4]. This makes it attractive for verifiable mathematical reasoning, where multiple completions can be sampled for the same prompt. We use an offline variant: completion groups are generated once, verified, filtered, and then reused for training.

Reasoning efficiency is now an active research area. Surveys describe the “overthinking” pattern in which models generate redundant or excessively long traces [7]. The `s1` work shows that test-time scaling can be controlled directly through budget forcing [2]. Our approach is complementary: instead of controlling the budget at inference time, we change the model's length preferences through post-training.

Finally, parameter-efficient fine-tuning makes small experiments practical. LoRA freezes the base model and trains low-rank updates in selected projections [1]. Here LoRA is not the object of study; it is the low-cost mechanism that makes a 50-step intervention reproducible.

## 3. Method

### 3.1 Training data and verification

The training source consists of high-effort completions for train-split mathematical problems. Only complete, valid groups are retained. The corrected export contains **459 problem groups** and **1,778 completions**, with **1,743 correct** and **35 incorrect** rows. Nine pilot problems lacked complete high-effort groups and never entered training. The trainer's 10% holdback leaves **413 fit groups / 1,598 completions**; the remaining 46 groups are not used for optimization.

A completion is correct only when it naturally reaches a parseable, exact boxed final answer. Length-censored rows are excluded from the final training cohort. Training rows are disjoint from the evaluation set.

### 3.2 Fixed strict-shortening objective

For a problem group, let `l_i` be the reasoning-token count of completion `i`, and consider correct completions. Define the normalized length position

```
p_i = (l_i - min_correct(l)) / (max_correct(l) - min_correct(l))
```

when the correct lengths vary. The fixed objective assigns explicit advantages:

```
A_i = 1 - p_i        for correct rows
A_i = -0.5           for verified incorrect rows
A_i = -1.0           for length-censored rows
```

Groups without a correct final or without an informative length preference are dropped. Consequently, the shortest correct completion in each group receives the largest positive advantage, while longer correct completions receive smaller positive advantages. No correct completion receives a negative advantage.

The training pipeline uses these explicit values as group-relative advantages in a token-mean offline-GRPO objective. The base model remains frozen; LoRA rank-16 updates are trained on q/k/v/o projections. Harmony control tokens are protected from negative updates so that length pressure does not teach the model to omit required structural tokens.

### 3.3 Adaptive ablation

The adaptive variant scales only the length-preference component by problem-specific pressure. If `pressure = price / 0.05`, then

```
A_i = max(0, 0.5 + pressure * (0.5 - p_i))   for correct rows
```

while incorrect rows retain `A_i = -0.5`. At pressure 1 this reduces exactly to the fixed objective. The zero floor is deliberate: adaptive pressure never directly suppresses a verified correct final. Prices are estimated from pilot evidence about whether extra high-effort reasoning appears useful for each problem.

### 3.4 Training configuration

Training uses a BF16 `unsloth/gpt-oss-20b-BF16` checkpoint at revision `5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e`, itself derived from `openai/gpt-oss-20b`. The LoRA configuration uses rank 16, alpha 32, configured dropout 0.05, and q/k/v/o target modules. The trainer logs effective dropout as zero because dropout is disabled during training. Optimization uses AdamW-BF16 with stochastic rounding, learning rate `1e-5`, microbatch 1, gradient accumulation 4, train seed 0, and 50 optimizer steps. The resulting adapter is merged into a full BF16 checkpoint.

## 4. Evaluation protocol

The frozen evaluation contains **871 mathematical problems**:

- **500 test-ID** held-out problems;
- **171 fresh** unique integer-answer MathArena items from pinned AIME 2025/2026, HMMT February/November 2025 and February 2026, BRUMO 2025, SMT 2025, and CMIMC 2025 datasets;
- **200 synthetic OOD** exact-answer items from OOD seed 0.

Controls are the unchanged base model at low, medium, and high effort. All arms use identical prompts and deterministic zero-based item indices as generation seeds. Generation uses temperature 1.0, top-p 1.0, repetition penalty 1.08, and a maximum output length of 65,536 tokens. One generation is evaluated per item.

Correctness requires an exact final answer. Length stops and zero-length finals count as failures. Uncertainty intervals are paired item-bootstrap 95% intervals. This design compares arms on identical items rather than treating the outputs as independent samples.

Before the full run, the checkpoint passed a 20-item behavioral gate: equal correctness to base on the gate, matching natural-box behavior, and 35.3% lower mean reasoning tokens. The full candidate eval also passed a first-40 preflight with 39/40 natural boxed finals and 36/40 correct answers.

## 5. Results

![Main evaluation comparison. Base low, medium, and high effort are gray; APEX is blue.](figures/apex-eval-hero.png)

### 5.1 Main frontier

| model | accuracy | correct | mean reasoning tokens | mean total output tokens |
|---|---:|---:|---:|---:|
| base low | 67.16% | 585/871 | 757.3 | 935.2 |
| base medium | 85.76% | 747/871 | 4,066.6 | 4,366.6 |
| base high | 89.21% | 777/871 | 16,291.6 | 16,766.4 |
| **APEX fixed** | **91.27%** | **795/871** | **11,279.8** | **11,569.9** |

Relative to base high, APEX improves accuracy by **+2.07 pp** with a paired 95% interval of **+0.11 to +4.02 pp**. It reduces mean reasoning tokens by **5,011.8 tokens/problem**, with a paired 95% interval of **−5,697.0 to −4,328.2**. This is a **30.76%** reduction. Total output tokens fall by a similar amount because final-answer length also decreases.

Relative to base medium, APEX is **+5.51 pp** more accurate but uses **7,213 more reasoning tokens/problem**. Thus the result should not be read as “medium-quality reasoning at medium cost.” It remains a high-reasoning model with a shortened high-effort tail.

### 5.2 Split behavior

![Evaluation across overall, test-ID, fresh, and OOD splits.](figures/apex-eval-grid.png)

| split | items | APEX accuracy | APEX mean reasoning | length stops | zero finals |
|---|---:|---:|---:|---:|---:|
| test-ID | 500 | 91.60% | 10,673.2 | 9 | 11 |
| fresh | 171 | 80.12% | 23,192.9 | 13 | 15 |
| OOD | 200 | 100.00% | 2,610.7 | 0 | 0 |
| overall | 871 | 91.27% | 11,279.8 | 22 | 26 |

The fresh split remains the hard tail. Base high reaches 78.36% on fresh with 31,367.7 mean reasoning tokens; APEX reaches 80.12% with 23,192.9. The paired fresh accuracy difference versus high is +1.75 pp but uncertain (−4.68 to +8.19 pp), while the token reduction remains large and statistically clear. The perfect OOD score should not be overinterpreted because the synthetic OOD split is easier for both models; base high already scores 98.5% there.

### 5.3 Formatting and failure modes

APEX naturally produces a parseable boxed final in **831/871 = 95.41%** rows. There are **22 length stops**, **26 zero-length finals**, and **3 call stops**. These rows are counted as failures rather than excluded. Formatting is therefore improved relative to high-effort base but remains a real limitation, especially on fresh problems.

## 6. Adaptive ablation

The adaptive variant passes the same small behavioral gate and base efficacy checks. On the full eval it reaches **90.70% accuracy** with **11,301.3** mean reasoning tokens. Compared directly with the fixed checkpoint, the paired differences are:

| adaptive − fixed | point estimate | paired 95% interval |
|---|---:|---:|
| accuracy | −0.57 pp | −2.41 to +1.26 pp |
| reasoning tokens/problem | +21.5 | −609.1 to +661.8 |
| total output tokens/problem | +3.2 | −625.2 to +642.8 |

The predeclared adaptive-win rule required at least 5% fewer mean reasoning tokens than fixed with paired accuracy lower bound no worse than −1 pp. It did not meet that rule. The correct interpretation is therefore not that adaptivity is impossible, but that this particular pilot-price estimator added complexity without measurable benefit.

## 7. Discussion

The main finding is that a very small amount of offline preference optimization can move a strong open reasoning model along a favorable accuracy-token frontier. The intervention does not require new reasoning demonstrations, a teacher model, inference-time budget forcing, or a hard token cap. It uses information already present in groups of high-effort samples: some correct traces are shorter than others.

Three caveats are important. First, this is one generation seed per item. Paired item bootstraps capture item-level uncertainty, but not generation-seed variance. Second, the benchmark is mathematical and integer-answer focused; the result may not transfer to code, proof writing, agentic tool use, or safety-critical settings. Third, length reduction is not universally desirable. Excessive compression can remove verification steps or make reasoning less robust. The persistent fresh-problem tail is consistent with that concern.

The negative adaptive ablation is also useful. It suggests that the dominant gain may come from the simple groupwise preference for shorter verified correct traces, not from the tested difficulty-dependent price shaping. Better difficulty estimation or online adaptation may still help, but the burden of evidence is now on those more complex methods.

## 8. Cost and reproducibility

Measured infrastructure cost in the original Modal environment was approximately **$1.55** for fixed-arm training, merging, and the 20-item gate, plus approximately **$7.80** app-attributed cost for the 871-row fixed evaluation. The adaptive train, gate, and eval had a conservative measured workspace delta of **$9.49**. The released model, evaluation graphics, and exact run metadata are public at [preferedev/gpt-oss-apex](https://huggingface.co/preferedev/gpt-oss-apex). Fixed run identifier: `fixed-trial-20261205054739`; control run: `eval-lean-20261204-210000`; eval rows SHA256: `bc7fbf7dab08fa38ac027f7cfb7421c61df1c3babb528534568ef979505e9561`.

## 9. Conclusion

APEX shows that strict group-relative shortening can reduce high-effort reasoning-token usage by **30.76%** while slightly improving held-out mathematical accuracy in `gpt-oss-20b`. The evidence supports the narrow claim under the frozen one-seed evaluation; it does not yet establish broad reasoning compression. The most important next steps are multi-seed evaluation, stronger fresh-problem analysis, explicit format hardening, and tests on non-mathematical reasoning distributions.

## References

[1] Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen. LoRA: Low-Rank Adaptation of Large Language Models. ICLR, 2022.

[2] Niklas Muennighoff, Zitong Yang, Weijia Shi, Xiang Lisa Li, Li Fei-Fei, Hannaneh Hajishirzi, Luke Zettlemoyer, Percy Liang, Emmanuel Candès, and Tatsunori Hashimoto. s1: Simple test-time scaling. EMNLP, 2025.

[3] John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, and Oleg Klimov. Proximal Policy Optimization Algorithms. arXiv:1707.06347, 2017.

[4] Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, Y. K. Li, Y. Wu, and Daya Guo. DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models. arXiv:2402.03300, 2024.

[5] OpenAI. gpt-oss-120b & gpt-oss-20b Model Card. arXiv:2508.10925, 2025.

[6] DeepSeek-AI. DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning. arXiv:2501.12948, 2025.

[7] Yang Sui, Yu-Neng Chuang, Guanchu Wang, Jiamu Zhang, Tianyi Zhang, Jiayi Yuan, Hongyi Liu, Andrew Wen, Shaochen Zhong, Na Zou, Hanjie Chen, and Xia Hu. Stop Overthinking: A Survey on Efficient Reasoning for Large Language Models. TMLR, 2025.

[8] Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten Bosma, Brian Ichter, Fei Xia, Ed Chi, Quoc Le, and Denny Zhou. Chain-of-Thought Prompting Elicits Reasoning in Large Language Models. NeurIPS, 2022.
