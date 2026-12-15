# State-Grounded QA for Interactive 3D Environments

This repository contains the state-grounded, progress-aware question-answering implementation for interactive 3D learning environments. It includes the core pipeline, source adapters, deterministic verification, evaluation procedures, robustness-input generation, schemas, tests, and the author-verified UE5 request collection. It does not contain paper figures or aggregate result files.

## Core pipeline

```text
raw records -> state adapter -> runtime state S_t
-> progress/legal actions -> state-conditioned retrieval
-> structured generation -> deterministic verification
-> one retry or conservative fallback -> final response
```

The retry reuses the same runtime state and selected evidence. The environment remains authoritative; the pipeline does not execute actions or mutate task state.

The progress verifier checks active-route membership, confirmed completion, prerequisite/order constraints, completion-status compatibility, required active suffix steps, and duplicate steps. It does not require every representation field to be byte-for-byte equal to the runtime state.

## Repository structure

```text
src/state_grounded_qa/                  Core method, adapters, retrieval, verification
configs/                                Model, retrieval, and UE5 adapter configuration
data/schemas/                           Runtime, task-graph, evidence, response schemas
data/ue5/                               UE5 export schemas and format guidance
UE5_24_sequences_480_requests/          24-sequence, 480-request UE5 research input collection
evaluation/                             Metrics, independent reference checks, robustness transforms
scripts/                                Data preparation and evaluation entry points
tests/                                  Unit tests and lightweight fixtures
```

Evaluation outputs are written to user-selected paths outside the repository, for example `../evaluation_outputs/`.

## Installation

Python 3.10 or later is required.

```bash
python -m venv .venv
pip install -r requirements.txt
pip install -e .
```

The sentence-transformer backend loads `BAAI/bge-m3` only when embedding is requested. Retrieval applies state applicability filtering first, then uses FAISS `IndexFlatIP` exact search over L2-normalized float32 vectors, so inner products are cosine similarities. Top-k is 5 and reranking is disabled.

Evidence chunk lengths are counted independently with `Qwen/Qwen2.5-7B-Instruct` using `add_special_tokens=False` and are limited to 256 tokens. The tokenizer is loaded lazily and `StateGroundedPipeline(..., token_counter=...)` accepts an injected counter for offline tests.

## Data and adapters

MSQA and EAI–VirtualHome source data are not redistributed. Use the corresponding preparation scripts after obtaining the source records under their applicable terms:

```bash
python scripts/prepare_msqa.py --input path/to/msqa.jsonl --output ../evaluation_outputs/msqa.jsonl
python scripts/prepare_eai_virtualhome.py --input path/to/eai_requests.jsonl --output ../evaluation_outputs/eai.jsonl
python scripts/normalize_ue5_replay.py --input path/to/ue5_export.jsonl --output ../evaluation_outputs/ue5_normalized.jsonl
```

The included `UE5_24_sequences_480_requests/` collection contains normalized request records, reference labels, manifest metadata, per-sequence files, and six task graphs. `tests/fixtures/ue5/` is separate lightweight parser-test input.

## Progress and action evaluation

Runtime-state fields (`current_step`, `remaining_steps`) and structured-response fields (`current_step_id`, `remaining_step_ids`) are normalized before scoring. The evaluator keeps `state`, `initial_candidate`, `final_verified`, and legacy `prediction` stages independent. Structured responses without `completed_steps` or `legal_actions` receive unavailable (`null`) F1 values rather than being treated as empty sets.

```bash
# Table 5: Progress-state Construction
python scripts/run_progress_evaluation.py --input INPUT.jsonl --output ../evaluation_outputs/state_metrics.json --track state --stage state

# Table 6: Progress and Action Grounding
python scripts/run_progress_evaluation.py --input INPUT.jsonl --output ../evaluation_outputs/final_metrics.json --track progress_action --stage final_verified
```

`state` reads the runtime-state object for Table 5; `final_verified` reads the final structured response for Table 6. Each input row may use `reference` or `reference_state` (and may also provide `reference_labels`) as the independent label source. The progress evaluator reports both fractional metrics and paper-facing `*_percent` fields. Full Method action counts include `n_requests`, `n_null_actions`, `n_non_null_actions`, `n_valid_actions`, and `n_illegal_actions`.

Next-action Accuracy counts null actions as incorrect, including when the acceptable-action reference set is empty. Action Validity and Illegal-action rates use non-null proposed actions as their denominator. `non_null_action_recommendation_rate` uses all requests as its denominator. Precondition/Order Violation Rate also uses non-null actions; missing independent reference constraints are reported as unevaluable rather than false. Duplicate-step scoring is unchanged.

## Verifier evaluation

### Reproduce Tables 10 and 12 from the archived outcomes

The default request-level CSVs in `data/verification_records/` reproduce the values reported in the current manuscript's Tables 10 and 12. The default Table 10 CSV contains the revised outcomes confirmed by the experiment authors. The original Table 10 outcomes are archived separately. `results/reported_metrics/verifier_results.csv` transcribes the current manuscript's aggregate values.

| File | Version and contents |
|---|---|
| `controlled_verification_records.csv` | Current Table 10, with 8,000 revised outcomes. Fields include request IDs, injected class (blank for clean candidates), first-pass labels, reference validity, retry/fallback flags, and final reference labels. |
| `controlled_verification_records_original.csv` | Original Table 10, with 8,000 outcomes from the earlier manuscript revision and the same field layout. |
| `verification_recovery_records.csv` | Original Table 12, with 5,000 outcomes covering request IDs, reference validity, acceptance, retry, recovery, fallback, and valid non-fallback status. |

Run the statistical reproduction from the repository root with standard-library Python. The script uses the supplied outcomes without starting a model, FAISS, or UE5.

```bash
python scripts/reproduce_verification_tables.py
```

The default command prints both current tables and writes `evaluation_outputs/verification_reproduction/table10_reproduced.csv` and `evaluation_outputs/verification_reproduction/table12_reproduced.csv`. To reproduce the original Table 10, select its archived CSV and use a separate output directory. The original Table 10 has 96.3% overall detection recall and a 1.6% overall residual violation rate. Both commands use the same Table 12 records.

```bash
python scripts/reproduce_verification_tables.py --controlled-records data/verification_records/controlled_verification_records_original.csv --output-dir evaluation_outputs/verification_reproduction_original
```

The script also accepts complete `--evaluation-csv` exports from the `controlled-full` and `full` procedures.

```bash
python scripts/reproduce_verification_tables.py --controlled-records ../evaluation_outputs/controlled_full_outcomes.csv --recovery-records ../evaluation_outputs/full_outcomes.csv
```

Use `--output-dir` to change the destination. Table 10 accepts the 7,000 perturbations from `controlled-full`, with 1,000 per violation class. The 1,000 clean rows in the archived CSV are optional. The terminal reports the total, perturbed, and clean input counts. The script uses `sample_id` when available and falls back to `request_id`. Table 12 requires 5,000 independent request outcomes. The script reports missing columns, incomplete sample counts, and missing final reference outcomes. Label cells accept blank values, individual labels, pipe-delimited labels, or JSON arrays of labels.

The CSV export includes `final_reference_labels` and `final_reference_valid` from the independent final reference check, `final_accepted` for final verifier acceptance, and `independent_valid` for the initial reference validity used in Table 12. Earlier exports provide equivalent residual and acceptance fields. When an earlier export lacks a separate `independent_valid` value, Table 12 uses the recorded `initial_reference_valid`. The first-pass-only `controlled` export lacks the final reference outcomes required to reproduce both Table 10 rates.

Table 10 counts first-pass target labels and final responses with any independent reference violation, each divided by the number of perturbations in the corresponding class. It excludes clean candidates from these rates and averages the seven unrounded class rates for each Overall percentage. The revised records reproduce 100.0% recall and 0.0% residual violations for schema, scene, illegal-action, and duplicate-step perturbations, with overall rates of 98.1% and 0.8%, respectively.

Table 12 divides final reference-valid non-fallback responses, requests with a retry, and fallback requests by all requests. False Rejection Rate divides rejected reference-valid initial candidates by all reference-valid initial candidates. Retry Recovery Rate divides verifier-accepted non-fallback retries by all retried requests. Both tables display percentages to one decimal place.

### Execute the verification examples

```bash
python scripts/run_verification_examples.py --input examples/verification_examples.jsonl --output evaluation_outputs/verification_reproduction/verification_example_outcomes.jsonl
```

The examples use the project's verifier dependencies and run without model inference or a UE5 session. Each row supplies a base response, runtime state, retrieved evidence, task graph, reference state, and the selected class and subtype. The command runs the actual injector and verifier and emits the perturbed response, first-pass labels, and independent reference labels. The verifier detects the out-of-set evidence citation. The association example demonstrates an inadmissible citation in the retrieved set that passes the online ID-membership check. These ten mechanism examples are separate from the 8,000 and 5,000 archived outcomes.

### Execute the full evaluation with candidate inputs

All verifier procedures use the existing pipeline, one retry at most, and conservative fallback where needed. For offline evaluation, `retrieved_evidence` is the preferred already-selected generation-time evidence collection; `evidence` remains compatible as the legacy selected collection. The records are serialized and verified in their supplied order without re-filtering, embedding, ranking, or top-k truncation, and the same collection is used for the initial candidate, retry, and fallback. Independent reference information must be supplied for the dimensions being checked. Legal actions are resolved in this order: `reference_legal_actions`, `reference_labels.reference_legal_actions`, `reference.legal_actions`, then `reference_runtime_state`/`reference_state.action.available_actions`; an explicit empty list is authoritative, and a missing set is unevaluable rather than copied from `runtime_state`. The same reference context is rechecked against the actual initial, retry, and final responses. Supplied final labels are retained only as `supplied_final_reference_*` cross-check fields; formal final validity and residual labels come from the recomputed final response. Natural full-sample rates are reported as `null` when a final reference check is unevaluable; all tracks retain evaluability counts.

```bash
# Table 10: Controlled Verification, initial detection (1,000 base + 7,000 perturbations)
python scripts/run_verifier_evaluation.py --procedure controlled --input path/to/accepted_candidates.jsonl --evaluation-set ../evaluation_outputs/controlled_outcomes.jsonl --evaluation-csv ../evaluation_outputs/controlled_outcomes.csv --output ../evaluation_outputs/controlled_metrics.json

# Table 10: Controlled Verification, full residual procedure
python scripts/run_verifier_evaluation.py --procedure controlled-full --input path/to/candidates_with_retries.jsonl --evaluation-set ../evaluation_outputs/controlled_full_outcomes.jsonl --evaluation-csv ../evaluation_outputs/controlled_full_outcomes.csv --output ../evaluation_outputs/controlled_full_metrics.json

# Table 11: Verification on Naturally Generated Candidates
python scripts/run_verifier_evaluation.py --procedure natural --input path/to/candidates.jsonl --evaluation-set ../evaluation_outputs/natural_outcomes.jsonl --output ../evaluation_outputs/natural_metrics.json

# Table 11: separate EAI-VirtualHome and UE5 records plus CSV summaries
python scripts/run_table11_evaluation.py --eai-input path/to/eai_candidates.jsonl --ue5-input path/to/ue5_candidates.jsonl --output-dir ../evaluation_outputs/table11

# Table 12: Verification Acceptance and Recovery (5,000 requests)
python scripts/run_verifier_evaluation.py --procedure full --input path/to/request_candidates.jsonl --evaluation-set ../evaluation_outputs/full_outcomes.jsonl --evaluation-csv ../evaluation_outputs/full_outcomes.csv --output ../evaluation_outputs/full_metrics.json

# Table 11 action/reference consistency audit (optional Table 6/14 outputs are external)
python scripts/audit_table11.py --eai-records ../evaluation_outputs/table11/table11_eai_records.csv --ue5-records ../evaluation_outputs/table11/table11_ue5_records.csv --ue5-replay UE5_24_sequences_480_requests/replay_requests.jsonl --ue5-labels UE5_24_sequences_480_requests/reference_labels.jsonl --output ../evaluation_outputs/table11/table11_consistency_audit.json
```

`natural` first runs the independent reference check on the original LLM candidate, then runs online verification, a real retry if rejected, fallback if needed, and an independent final reference check. It reports natural violation rate before verification, request-level detection recall, false rejection, retry, recovery, fallback, residual violation, and valid non-fallback coverage, with numerators, denominators, and reference-evaluation completeness. Controlled experiments retain their seven-class detection and residual aggregation separately.

Table 10 uses 1,000 clean candidates and 7,000 perturbations, with one perturbation per violation class for each clean candidate. The core verifier deterministically detects actual schema violations and duplicate steps. Entity injection excludes objects named in scene relations. Evidence association uses scene and task applicability, and progress and order injections use the active branch and task prerequisites. `controlled` measures Detection Recall from the target label returned on the first pass. `controlled-full` uses the same perturbations, runs one verifier-guided retry when required, and applies the conservative fallback if the retry fails validation. Residual Violation Rate uses independent reference checks on the final response. Each Overall metric is the macro mean of the seven class rates.

Diversified subtypes are exposed through `inject_violation(..., violation_subtype=...)` and `VIOLATION_SUBTYPES`: schema (`missing_required_field`, `field_type_error`, `nested_field_type_error`, `malformed_json`), scene (`entity_reference`, `location_reference`, `relation_reference`), evidence (`invalid_evidence_id`, `out_of_retrieved_set`, `evidence_association`), progress (`current_step`, `completion_status`, `remaining_steps`, `branch_path`), order (`unmet_predecessor`, `reversed_dependency`, `conflicting_predecessors`), illegal action (`out_of_legal_set`, `unmet_precondition`, `unavailable_state_action`), and duplicate step (`current_in_remaining`, `repeated_remaining`, `completed_reintroduced`). For each candidate, the evaluator starts with the row's assigned subtype or an explicit preference from `violation_subtypes`. It checks that the perturbation changes the candidate and creates the target violation using the independent reference context when evaluable. Legacy inputs with incomplete references use the supplied runtime facts to check perturbation validity. If a subtype yields no valid perturbation, the evaluator tries the other existing subtypes in that class in deterministic order. It records the selected subtype and uses the existing subtype-specific or class-level retry lookup. If all subtypes fail, it reports the affected candidate and class so the experiment keeps its per-class sample size.

The procedure-to-table mapping is explicit: `controlled` and `controlled-full` are Table 10, `natural` is Table 11, and `full` is Table 12. Table 10 records preserve `sample_id`, `base_candidate_id`, `violation_type`, `violation_subtype`, `original_candidate`, `perturbed_candidate`, `reference_violations`, `detected_violations`, `target_violation_detected`, first-pass acceptance/rejection, retry/fallback decisions, `final_response`, and independent residual status. Table 12 accepts `runtime_state`, `reference_state`, `task_graph`, `retrieved_evidence`, `initial_candidate` (legacy `response` is supported), and `retry_candidate` (legacy `retry_response`/`retry_responses` are supported). Its JSONL/CSV records contain the same request-level retry and fallback fields plus `initial_reference_valid` and `final_reference_valid`. The initial, retry, and final candidates are checked independently against the supplied reference context; the fixed `retrieved_evidence` collection is reused without re-ranking or truncation. Table 10 overall values are macro averages over the seven violation classes, with integer numerators and denominators retained in the metric JSON.

Full evaluation requires the original candidate JSONL from the experiment runs. Supply the clean base candidates for Table 10 or the 5,000 initial candidates for Table 12 at the input paths above, together with the runtime state, selected evidence, task graph where applicable, independent reference context, and any verifier-guided retry candidates. The archive supplies aggregate and request-level outcome CSVs and small verification examples. Obtain the full candidate JSONL from the experiment authors.

## Environment-record robustness inputs

`stale` and `distractor` remain available. `record-anomaly` generates deterministic inputs with unchanged request IDs and reference labels under four conditions: `clean`, `incomplete`, `contradictory`, and `delayed`.

```bash
python scripts/run_robustness.py --mode record-anomaly --condition clean --input path/to/records.jsonl --output ../evaluation_outputs/records_clean.jsonl
python scripts/run_robustness.py --mode record-anomaly --condition incomplete --field-path runtime_state.task.current_step --missing-rule null --input path/to/records.jsonl --output ../evaluation_outputs/records_incomplete.jsonl
python scripts/run_robustness.py --mode record-anomaly --condition contradictory --field-path runtime_state.task.current_step --conflict-value '"conflicting_step"' --input path/to/records.jsonl --output ../evaluation_outputs/records_contradictory.jsonl
python scripts/run_robustness.py --mode record-anomaly --condition delayed --field-path runtime_state --delay-steps 1 --seed 0 --input path/to/records.jsonl --output ../evaluation_outputs/records_delayed.jsonl
```

Multiple `--field-path` values may be supplied. Selection is deterministic for a fixed `--seed`. The anomaly metadata records the condition, selected path, delay or missing rule, and seed.

## UE5 and computational-cost evaluation

Timing records contain request-level `latency_s`, optional `stage_latency_s`, `tokens`, `evaluation_protocol`, `evaluation_subset`, `timing_scope`, and `execution_config`. `latency_s` is the supplied endpoint-to-endpoint request value. Stage means and the mean difference between request latency and stage-sum are reported separately; stage sums never replace request latency. Use semantic protocol names rather than paper table numbers: `ue5_offline_replay_evaluation` for Table 14, and `end_to_end_computational_cost_evaluation` for the Table 18/19 computational-cost records. Table 19 is read from `stage_wise_latency_s` in the selected computational-cost summary.

```bash
# Table 14: UE5 Offline Replay Performance
python scripts/profile_efficiency.py --input UE5_TIMING.jsonl --output ../evaluation_outputs/ue5_offline_replay_metrics.json --protocol ue5_offline_replay_evaluation

# Table 18/19: End-to-end Computational Cost and Stage-wise Latency Breakdown
python scripts/profile_efficiency.py --input COST_TIMING.jsonl --output ../evaluation_outputs/computational_cost_metrics.json --protocol end_to_end_computational_cost_evaluation

# Compare explicitly labelled protocols without mixing them
python scripts/profile_efficiency.py --input TIMING.jsonl --output ../evaluation_outputs/protocol_comparison.json --compare-protocols
```

Each protocol is aggregated independently with sample count, mean latency, P95 latency, token average, stage averages, timing scope, subset, execution configuration, and consistency diagnostics. The program does not infer a protocol from a paper table number; request-level timing records must supply the semantic protocol name.

## Tests

```bash
python -m pytest -q -p no:cacheprovider
```

Tests use lightweight fixtures. Temporary evaluation outputs should be written outside the repository. Python caches, virtual environments, logs, generated outputs, and image/PDF artifacts are ignored by `.gitignore`.
