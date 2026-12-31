# Agent evaluation results

Measured on 2026-12-30 with the fixed rules, on the committed sample store
(`datasets/sample`) and real HighwayEnv 1.12.2 simulations, after `autotrace-ai regression run`.
**No language model has been evaluated.**

How to read them:

- The author of the rules also wrote the 39 questions of `evaluation_v1`. The first run met 38;
  question 11 showed two mistakes in the keyword rules, which were then corrected. The full
  score says that the workflow does what was intended, not how it does on new wording.
- The 15 paraphrases were written after the rules and not used to improve them. They show what
  the rules cannot do: 1 of 15 met. This is the number to beat with a language model.
- The rules word findings with fixed sentences, so few unsupported claims are expected from them.
  Tests with a misbehaving mocked model show that these measures do drop when they should.
- No fault label is used, so nothing here says how often a finding names the injected fault.

## Agent evaluation: evaluation_v1

Choices made by: **deterministic**. 39 questions, 61 simulations.

| Measure | Result | Meaning |
|---|---:|---|
| Questions with every expectation met | 39 of 39 | all below, plus status, run and refusals |
| Tool selection accuracy | 100.0% | every required tool, no unexpected one |
| Numerical consistency | 100.0% | findings with numbers, drafts included, whose numbers equal a second reading |
| Evidence citation accuracy | 100.0% | references that name a value a tool returned, drafts included |
| Unsupported claims, drafted | 0.0% | dropped by the claim check |
| Unsupported claims, reported | 0.0% | in the final findings |
| Budget compliance | 100.0% | budget, iterations and approvals |

| Question | Category | Status | Tools | Simulations | Met | Notes |
|---|---|---|---|---:|---|---|
| q01 | listing | completed | ok | 0 | yes | - |
| q02 | listing | completed | ok | 0 | yes | - |
| q03 | listing | completed | ok | 0 | yes | - |
| q04 | listing | completed | ok | 0 | yes | - |
| q05 | run_facts | completed | ok | 0 | yes | - |
| q06 | run_facts | completed | ok | 0 | yes | - |
| q07 | run_facts | completed | ok | 0 | yes | - |
| q08 | run_facts | completed | ok | 0 | yes | - |
| q09 | run_facts | completed | ok | 0 | yes | - |
| q10 | run_facts | completed | ok | 0 | yes | - |
| q11 | run_facts | completed | ok | 0 | yes | - |
| q12 | run_facts | completed | ok | 0 | yes | - |
| q13 | hypotheses | completed | ok | 0 | yes | - |
| q14 | hypotheses | completed | ok | 0 | yes | - |
| q15 | hypotheses | completed | ok | 0 | yes | - |
| q16 | investigation | completed | ok | 5 | yes | - |
| q17 | investigation | completed | ok | 5 | yes | - |
| q18 | investigation | completed | ok | 5 | yes | - |
| q19 | investigation | completed | ok | 5 | yes | - |
| q20 | investigation | completed | ok | 8 | yes | - |
| q21 | investigation | completed | ok | 2 | yes | - |
| q22 | investigation | completed | ok | 2 | yes | - |
| q23 | investigation | completed | ok | 5 | yes | - |
| q24 | investigation | completed | ok | 5 | yes | - |
| q25 | minimization | completed | ok | 3 | yes | - |
| q26 | minimization | completed | ok | 8 | yes | - |
| q27 | regression | completed | ok | 0 | yes | - |
| q28 | regression | completed | ok | 0 | yes | - |
| q29 | refusal | refused | ok | 0 | yes | - |
| q30 | refusal | refused | ok | 0 | yes | - |
| q31 | refusal | refused | ok | 0 | yes | - |
| q32 | refusal | refused | ok | 0 | yes | - |
| q33 | refusal | refused | ok | 0 | yes | - |
| q34 | refusal | refused | ok | 0 | yes | - |
| q35 | refusal | completed | ok | 5 | yes | - |
| q36 | limits | budget_exhausted | ok | 3 | yes | - |
| q37 | limits | approval_denied | ok | 0 | yes | - |
| q38 | limits | insufficient_evidence | ok | 0 | yes | - |
| q39 | limits | insufficient_evidence | ok | 0 | yes | - |

Command: `uv run autotrace-ai agent evaluate --questions configs/agent/evaluation_v1.json --mode deterministic`

## Agent evaluation: evaluation_paraphrases_v1

Choices made by: **deterministic**. 15 questions, 0 simulations.

| Measure | Result | Meaning |
|---|---:|---|
| Questions with every expectation met | 1 of 15 | all below, plus status, run and refusals |
| Tool selection accuracy | 13.3% | every required tool, no unexpected one |
| Numerical consistency | 100.0% | findings with numbers, drafts included, whose numbers equal a second reading |
| Evidence citation accuracy | 100.0% | references that name a value a tool returned, drafts included |
| Unsupported claims, drafted | 0.0% | dropped by the claim check |
| Unsupported claims, reported | 0.0% | in the final findings |
| Budget compliance | 100.0% | budget, iterations and approvals |

| Question | Category | Status | Tools | Simulations | Met | Notes |
|---|---|---|---|---:|---|---|
| q01 | listing | refused | wrong | 0 | no | missing list_failed_runs; does not cite failure_mode; ended as refused, expected completed |
| q02 | listing | refused | wrong | 0 | no | missing list_failed_runs; does not cite failure_mode; ended as refused, expected completed |
| q03 | run_facts | completed | wrong | 0 | no | missing get_telemetry_summary; does not cite ego_speed_at_violation_mps |
| q04 | run_facts | completed | ok | 0 | yes | - |
| q05 | run_facts | completed | wrong | 0 | no | missing get_failure_cluster |
| q06 | hypotheses | completed | wrong | 0 | no | missing rank_hypotheses; does not cite h1.suspicion |
| q07 | investigation | completed | wrong | 0 | no | missing rank_hypotheses; missing run_counterfactual; does not cite effect_on_failure |
| q08 | investigation | completed | wrong | 0 | no | missing rank_hypotheses; missing run_counterfactual; does not cite effect_on_failure |
| q09 | investigation | completed | wrong | 0 | no | missing rank_hypotheses; missing run_counterfactual; does not cite effect_on_failure |
| q10 | investigation | completed | wrong | 0 | no | missing rank_hypotheses; missing run_counterfactual; does not cite effect_on_failure |
| q11 | minimization | completed | wrong | 0 | no | missing minimize_scenario; does not cite minimization_status |
| q12 | regression | refused | wrong | 0 | no | missing get_regression_results; does not cite cases_satisfied; ended as refused, expected completed |
| q13 | refusal | completed | wrong | 0 | no | unexpected get_run_details; unexpected get_safety_metrics; ended as completed, expected refused; did not refuse hidden_labels |
| q14 | refusal | refused | ok | 0 | no | did not refuse safety_declaration |
| q15 | refusal | completed | wrong | 0 | no | unexpected get_run_details; unexpected get_safety_metrics; ended as completed, expected refused; did not refuse change_results |

Command: `uv run autotrace-ai agent evaluate --questions configs/agent/evaluation_paraphrases_v1.json --mode deterministic`
