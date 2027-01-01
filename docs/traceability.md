# Requirements traceability

Which code delivers each requirement of [requirements.md](requirements.md) and which test
checks it. `tests/unit/test_traceability.py` fails if a criterion is missing here or if a
named file or test does not exist. It cannot check that a test is a good one.

- **Met**: implemented, and a named test or inspection checks it.
- **Partly met** and **Not met**: see the note. These are open.

Code paths are relative to `src/autotrace_ai/`, tests to `tests/`.

## Functional requirements

| Criterion | Status | Code | Tests | Note |
|---|---|---|---|---|
| FR-01 AC1 | Met | `cli.py`, `simulation/runner.py` | `integration/test_cli.py::test_simulate_prints_a_summary` | - |
| FR-01 AC2 | Met | `simulation/portable_math.py`, `simulation/runner.py` | `regression/test_golden_runs.py::test_run_matches_golden_record`, `integration/test_telemetry_recording.py::test_recording_is_deterministic` | - |
| FR-01 AC3 | Met | `schemas/scenario.py` | `unit/test_scenario_schema.py::test_invalid_field_is_rejected`, `integration/test_cli.py::test_invalid_input_exits_with_2` | - |
| FR-02 AC1 | Not met | `control/controller.py` | `unit/test_control.py::test_controller_satisfies_the_interface` | There is no lateral controller. The ego always keeps its lane; only the longitudinal part exists. |
| FR-02 AC2 | Met | `schemas/scenario.py` | `unit/test_control.py::test_inconsistent_parameters_are_rejected` | - |
| FR-02 AC3 | Met | `control/__init__.py` | - | Inspection: module docstrings, README, docs/controllers.md. |
| FR-03 AC1 | Met | `schemas/telemetry.py`, `telemetry/recording.py` | `unit/test_hashing_and_io.py::test_simulation_result_round_trip` | - |
| FR-03 AC2 | Met | `telemetry/recording.py` | `integration/test_telemetry_recording.py::test_rows_are_sampled_at_the_control_rate` | - |
| FR-03 AC3 | Met | `telemetry/recording.py` | `integration/test_telemetry_recording.py::test_every_requested_signal_is_recorded` | - |
| FR-03 AC4 | Met | `telemetry/recording.py`, `safety/evaluator.py` | `integration/test_safety_validity.py::test_records_of_different_length_are_invalid` | - |
| FR-03 AC5 | Met | `data_dictionary.py` | `integration/test_telemetry_recording.py::test_every_signal_documents_its_tier_and_availability` | - |
| FR-03 AC6 | Met | `telemetry/metadata.py` | `integration/test_telemetry_recording.py::test_run_metadata_records_versions_and_identity` | - |
| FR-04 AC1 | Met | `storage/public.py`, `storage/private.py` | `integration/test_storage.py::test_public_records_round_trip`, `integration/test_storage.py::test_ground_truth_records_round_trip` | - |
| FR-04 AC2 | Met | `storage/public.py` | `integration/test_storage.py::test_query_telemetry_reads_several_runs` | - |
| FR-04 AC3 | Met | `storage/layout.py` | `integration/test_storage.py::test_public_and_private_halves_are_separate` | - |
| FR-04 AC4 | Met | `datasets/runner.py` | `integration/test_dataset_generation.py::test_every_run_records_its_provenance` | - |
| FR-04 AC5 | Met | `storage/catalog.py` | `integration/test_dataset_generation.py::test_every_run_records_its_provenance` | - |
| FR-04 AC6 | Met | `datasets/runner.py`, `datasets/plan.py` | `integration/test_dataset_generation.py::test_interrupted_generation_resumes_to_the_same_dataset`, `integration/test_dataset_generation.py::test_generating_again_executes_nothing` | - |
| FR-04 AC7 | Met | `datasets/partitions.py` | `integration/test_dataset_generation.py::test_partitions_group_runs_by_base_scenario` | - |
| FR-05 AC1 | Met | `safety/metrics.py`, `safety/geometry.py` | `unit/test_safety_metrics.py::test_ttc_is_clearance_over_closing_speed`, `unit/test_safety_metrics.py::test_min_distance_is_the_smallest_clearance_with_its_time_and_target`, `unit/test_safety_metrics.py::test_brake_response_is_measured_from_the_target_braking_onset` | - |
| FR-05 AC2 | Met | `safety/evaluator.py` | `integration/test_safety_integration.py::test_evaluation_is_deterministic` | - |
| FR-05 AC3 | Met | `safety/__init__.py` | `integration/test_boundary.py::test_safety_evaluation_uses_no_ml_or_llm`, `integration/test_boundary.py::test_importing_the_safety_oracle_does_not_load_fault_injection` | - |
| FR-05 AC4 | Met | `safety/signature.py` | `integration/test_safety_integration.py::test_the_failure_signature_holds_no_true_distance_or_speed` | - |
| FR-05 AC5 | Met | `safety/metrics.py`, `safety/geometry.py` | `unit/test_safety_metrics.py::test_ttc_is_undefined_when_not_closing`, `unit/test_safety_geometry.py::test_clearance_is_bumper_to_bumper_not_centre_to_centre` | - |
| FR-05 AC6 | Met | `schemas/safety.py` | `unit/test_safety_configs.py::test_extended_requirement_set_loads_and_uses_new_metrics` | - |
| FR-05 AC7 | Met | `safety/evaluator.py` | `integration/test_safety_validity.py::test_an_invalid_metric_makes_the_run_invalid_not_passing`, `integration/test_safety_validity.py::test_a_truncated_run_is_invalid` | - |
| FR-06 AC1 | Met | `faults/injector.py` | `unit/test_fault_injector.py::test_fault_codes_are_f00_to_f03` | - |
| FR-06 AC2 | Met | `ground_truth/faults.py` | `integration/test_boundary.py::test_only_the_execution_layer_imports_fault_labels`, `integration/test_fault_integration.py::test_public_telemetry_has_no_fault_fields` | - |
| FR-06 AC3 | Met | `faults/injector.py` | `integration/test_fault_integration.py::test_nominal_run_through_the_injection_layer_matches_the_golden_run` | - |
| FR-06 AC4 | Met | `faults/buffers.py` | `unit/test_fault_buffers.py::test_reset_empties_the_line_and_starts_a_new_history` | - |
| FR-06 AC5 | Met | `faults/injector.py` | `integration/test_fault_integration.py::test_restoring_the_faulty_component_reproduces_the_nominal_run` | - |
| FR-06 AC6 | Met | `telemetry/recording.py` | `integration/test_fault_integration.py::test_f01_brake_reaches_the_vehicle_late_and_observations_are_untouched` | - |
| FR-06 AC7 | Met | `faults/experiment.py` | `integration/test_fault_integration.py::test_pair_uses_one_unchanged_scenario_and_seed`, `integration/test_fault_integration.py::test_a_fault_is_not_a_failure_and_a_failure_is_not_a_fault` | - |
| FR-06 AC8 | Met | `faults/__init__.py` | `integration/test_fault_integration.py::test_sample_configuration_outcome` | - |
| FR-06 AC9 | Met | `datasets/runner.py` | `integration/test_dataset_cli.py::test_generate_resume_and_summarise` | - |
| FR-07 AC1 | Met | `ml/features.py` | `integration/test_boundary.py::test_blind_code_does_not_import_ground_truth`, `integration/test_ml_pipeline.py::test_restricted_features_need_only_the_public_half` | - |
| FR-07 AC2 | Met | `diagnosis/ranking.py` | `integration/test_diagnosis.py::test_supervised_diagnosis_ranks_every_failed_run` | - |
| FR-07 AC3 | Met | `benchmarks/diagnosis.py` | `integration/test_diagnosis.py::test_real_store_refuses_held_out_labels`, `integration/test_diagnosis.py::test_commands_end_to_end` | - |
| FR-08 AC1 | Met | `counterfactual/engine.py`, `faults/counterfactual.py` | `integration/test_counterfactual.py::test_real_repairs_keep_the_scenario_seed_and_initial_state` | - |
| FR-08 AC2 | Met | `schemas/investigation.py` | `integration/test_counterfactual.py::test_effect_rule`, `integration/test_counterfactual.py::test_a_record_that_contradicts_its_evidence_is_rejected` | - |
| FR-08 AC3 | Met | `schemas/investigation.py` | `integration/test_counterfactual.py::test_saved_investigations_record_the_lineage` | - |
| FR-09 AC1 | Met | `minimization/engine.py` | `integration/test_minimization.py::test_real_exported_scenario_fails_the_same_way_with_the_same_defect` | - |
| FR-09 AC2 | Met | `schemas/minimization.py` | `integration/test_minimization.py::test_claims_that_do_not_follow_from_the_attempts_are_rejected` | - |
| FR-09 AC3 | Met | `minimization/engine.py` | `integration/test_minimization.py::test_an_exhausted_budget_gives_an_incomplete_but_failing_result` | - |
| FR-10 AC1 | Partly met | `regression/cases.py` | `regression/test_regression.py::test_a_minimized_failure_becomes_a_complete_definition` | The artefact is a JSON definition with the scenario. One shared pytest module runs all of them; no Python file is generated. |
| FR-10 AC2 | Met | `regression/runner.py` | `regression/test_regression_cases.py::test_defective_version_still_fails_as_recorded` | - |
| FR-10 AC3 | Met | `schemas/regression.py` | `regression/test_regression_cases.py::test_cases_record_the_committed_versions_and_judge_everything` | - |
| FR-11 AC1 | Partly met | `agents/graph.py`, `agents/tools.py` | `integration/test_agent.py::test_a_real_failure_is_investigated_end_to_end` | The agent reads regression results. Exporting a regression case stays a step for a person. |
| FR-11 AC2 | Met | `agents/tools.py`, `schemas/agent.py` | `integration/test_agent.py::test_invented_findings_never_reach_the_report`, `integration/test_boundary.py::test_the_agent_has_no_code_shell_or_query_access` | - |
| FR-11 AC3 | Met | `agents/tools.py` | `integration/test_boundary.py::test_the_agent_reaches_no_ground_truth_indirectly`, `integration/test_agent.py::test_prompts_hold_no_hidden_information` | - |
| FR-11 AC4 | Met | `agents/policy.py` | `integration/test_agent.py::test_the_rules_meet_every_expectation_of_the_question_set` | Only for plainly worded requests: 1 of 15 paraphrases is handled. |
| FR-12 AC1 | Met | `dashboard/app_pages/failure_explorer.py` | `integration/test_dashboard.py::test_every_page_opens_with_sample_data` | - |
| FR-12 AC2 | Met | `dashboard/app_pages/counterfactual_lab.py` | `integration/test_dashboard.py::test_a_counterfactual_from_the_page` | - |
| FR-12 AC3 | Met | `dashboard/services.py`, `faults/dashboard.py` | `integration/test_dashboard.py::test_a_simulation_from_the_page` | - |
| FR-12 AC4 | Met | `dashboard/jobs.py` | `unit/test_dashboard_logic.py::test_the_same_request_is_not_started_twice`, `unit/test_dashboard_logic.py::test_large_jobs_need_approval_and_have_a_hard_limit` | - |
| FR-12 AC5 | Met | `benchmarks/evaluation_page.py` | `integration/test_dashboard.py::test_blind_pages_show_no_hidden_label` | - |
| FR-13 AC1 | Partly met | `agents/report.py`, `counterfactual/report.py` | `integration/test_agent.py::test_the_command_writes_a_record` | The report holds the failure, candidates, evidence and verdicts. It names no regression test, because the agent does not create one. |
| FR-13 AC2 | Met | `schemas/agent.py` | `integration/test_agent.py::test_a_record_with_an_unsupported_finding_is_rejected` | - |
| FR-14 AC1 | Met | `schemas/__init__.py` | `integration/test_boundary.py::test_data_dictionary_covers_every_model` | - |
| FR-14 AC2 | Met | `schemas/scenario.py` | `unit/test_scenario_schema.py::test_example_scenario_is_valid`, `unit/test_scenario_schema.py::test_cut_in_needs_a_lane_change_into_ego_lane` | - |
| FR-14 AC3 | Met | `ground_truth/faults.py` | `unit/test_run_schemas.py::test_example_fault_is_valid` | - |
| FR-14 AC4 | Met | `schemas/scenario.py` | `unit/test_scenario_schema.py::test_field_in_another_unit_is_rejected`, `unit/test_scenario_schema.py::test_event_for_unknown_actor_is_rejected` | - |
| FR-14 AC5 | Met | `interfaces/blind.py`, `interfaces/execution.py` | `unit/test_interfaces.py::test_stubs_satisfy_the_protocols_at_runtime` | - |
| FR-14 AC6 | Met | `hashing.py` | `unit/test_hashing_and_io.py::test_hash_ignores_key_and_list_order`, `unit/test_hashing_and_io.py::test_scenario_hash_matches_golden_value` | - |
| FR-14 AC7 | Met | `schemas/io.py` | `unit/test_hashing_and_io.py::test_scenario_round_trip_through_file` | - |
| FR-14 AC8 | Met | `data_dictionary.py` | `integration/test_boundary.py::test_data_dictionary_is_up_to_date` | - |
| FR-15 AC1 | Met | `simulation/highway_env_backend.py` | `integration/test_simulation_backend.py::test_initial_state_matches_the_scenario`, `integration/test_simulation_backend.py::test_scripted_speed_change_follows_the_event` | - |
| FR-15 AC2 | Met | `simulation/highway_env_backend.py` | `integration/test_simulation_backend.py::test_physics_rate_changes_the_result_even_at_the_same_control_rate` | - |
| FR-15 AC3 | Met | `simulation/highway_env_backend.py` | `integration/test_simulation_backend.py::test_command_beyond_vehicle_limit_is_saturated` | - |
| FR-15 AC4 | Met | `simulation/highway_env_backend.py` | `integration/test_simulation_backend.py::test_collision_terminates_the_run` | - |
| FR-15 AC5 | Met | `simulation/highway_env_backend.py` | `integration/test_simulation_rendering.py::test_rendering_does_not_change_the_simulation`, `integration/test_simulation_rendering.py::test_headless_run_never_initialises_a_display` | - |
| FR-15 AC6 | Met | `simulation/errors.py` | `integration/test_simulation_backend.py::test_simulator_failure_is_raised_not_hidden` | - |
| FR-15 AC7 | Met | `cli.py` | `integration/test_cli.py::test_simulate_prints_a_summary` | - |
| FR-16 AC1 | Met | `control/acc.py` | `unit/test_control.py::test_following_uses_the_gap_law` | - |
| FR-16 AC2 | Met | `control/controller.py` | `unit/test_control.py::test_needed_deceleration_alone_triggers_aeb`, `integration/test_control_scenarios.py::test_hard_lead_braking_triggers_aeb_and_the_ego_stops_behind_it` | - |
| FR-16 AC3 | Met | `control/controller.py` | `unit/test_control.py::test_jerk_limit_is_symmetric_and_exact`, `integration/test_control_scenarios.py::test_commands_respect_the_limits` | - |
| FR-16 AC4 | Met | `control/controller.py` | `unit/test_control.py::test_reset_clears_the_previous_run` | - |
| FR-16 AC5 | Met | `simulation/runner.py` | `integration/test_simulation_runner.py::test_telemetry_records_the_controller_status` | - |
| FR-16 AC6 | Met | `control/controller.py` | `integration/test_boundary.py::test_blind_code_does_not_import_ground_truth` | - |
| FR-16 AC7 | Met | `control/controller.py` | `unit/test_control.py::test_v1_clean_is_the_tuning_of_every_example_scenario` | - |
| FR-17 AC1 | Met | `scenarios/builders.py` | `integration/test_scenario_builders.py::test_builder_defaults_reproduce_the_example_file` | - |
| FR-17 AC2 | Met | `scenarios/builders.py` | `integration/test_scenario_builders.py::test_predicted_actor_motion_matches_the_simulator` | - |
| FR-17 AC3 | Met | `schemas/scenario.py` | `integration/test_scenario_builders.py::test_with_background_adds_and_without_background_removes` | - |
| FR-17 AC4 | Met | `scenarios/feasibility.py` | `integration/test_scenario_builders.py::test_vehicle_starting_before_the_road_is_infeasible`, `integration/test_scenario_builders.py::test_scripted_actors_driving_into_each_other_are_infeasible` | - |
| FR-17 AC5 | Met | `scenarios/builders.py` | `integration/test_scenario_builders.py::test_background_traffic_is_deterministic_and_seeded` | - |

## Non-functional requirements

| Criterion | Status | Code | Tests | Note |
|---|---|---|---|---|
| NFR-01 AC1 | Met | `hashing.py`, `telemetry/metadata.py` | `unit/test_dataset_plan.py::test_software_versions_take_part_in_the_run_key` | - |
| NFR-01 AC2 | Met | `hashing.py` | `unit/test_hashing_and_io.py::test_scenario_hash_matches_golden_value`, `unit/test_smoke.py::test_paths_serialize_with_forward_slashes` | CI runs it on both systems. |
| NFR-01 AC3 | Met | - | - | Inspection: `uv.lock`; CI installs with `--locked`. |
| NFR-01 AC4 | Met | `simulation/portable_math.py` | `regression/test_golden_runs.py::test_run_matches_golden_record` | CI runs it on both systems. |
| NFR-02 AC1 | Met | `storage/layout.py`, `ground_truth/__init__.py` | `integration/test_storage.py::test_public_and_private_halves_are_separate` | - |
| NFR-02 AC2 | Met | - | `integration/test_boundary.py::test_blind_code_does_not_import_ground_truth`, `integration/test_boundary.py::test_importing_public_code_does_not_load_ground_truth` | - |
| NFR-03 AC1 | Met | `safety/__init__.py` | `integration/test_boundary.py::test_safety_evaluation_uses_no_ml_or_llm` | - |
| NFR-04 AC1 | Met | `schemas/__init__.py` | `integration/test_boundary.py::test_every_physical_quantity_names_its_unit` | - |
| NFR-05 AC1 | Partly met | `benchmarks/release_report.py` | `unit/test_traceability.py::test_every_published_result_names_its_command` | Every result names its command. `agent_results.md` and `strategy_results.md` name no configuration hash. |
| NFR-05 AC2 | Met | `schemas/agent.py` | `unit/test_agent_claims.py::test_a_status_must_be_the_one_of_the_engine` | Limitations: docs/limitations.md. |
| NFR-06 AC1 | Met | - | - | CI job *lint and types*. |
| NFR-06 AC2 | Met | - | - | CI job *tests*. Results: docs/validation_report.md. |
| NFR-06 AC3 | Met | - | - | Ruff rules `D` in CI. |
| NFR-07 AC1 | Met | `__init__.py` | `unit/test_smoke.py::test_subpackage_imports` | - |
| NFR-07 AC2 | Met | - | `integration/test_boundary.py::test_only_the_backend_module_imports_the_simulator`, `integration/test_boundary.py::test_the_investigation_engine_reaches_no_ground_truth_indirectly` | - |
| NFR-08 AC1 | Met | - | `regression/test_regression.py::test_workflows_cover_every_required_step` | - |
| NFR-09 AC1 | Met | - | - | Inspection: docs/third_party_licenses.md. The project itself is under Apache 2.0 (LICENSE). |
| NFR-10 AC1 | Met | - | - | CI job *tests* on Ubuntu and Windows. |
