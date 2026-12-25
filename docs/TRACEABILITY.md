# 🔗 Traceability

<!-- Written by scripts/documents.py. Do not edit by hand. -->

From the need to the evidence. The test suite fails if a requirement has no test, or if a test names a requirement that does not exist.

| ID | Need | Limit | Result | Automatic tests | Risks |
|---|---|---|---|---|---|
| REQ-01 | Nobody gets a number from a file that is not a usable image. | Refuse unusable input with a reason code. At least 100% | 100.0% ✅ met | `test_inputs.py::test_broken_input_is_refused_with_the_right_code`<br>`test_inputs.py::test_missing_and_damaged_files_are_refused` | FM-01 |
| REQ-02 | Nuclei are found one by one. | Mean object F1 (IoU 0.5) on clean test images. At least 0.85 | 0.899 ✅ met | `test_metrics.py::test_perfect_result_scores_one`<br>`test_metrics.py::test_one_missed_nucleus` | FM-02, FM-03 |
| REQ-03 | The stained area is right. | Mean foreground Dice on clean test images. At least 0.90 | 0.930 ✅ met | `test_metrics.py::test_half_shifted_box_by_hand` | FM-02 |
| REQ-04 | The cell count can be trusted. | Median absolute count error on clean test images. At most 5% | 5.4% ❌ not met | `test_metrics.py::test_count_error_goes_up_for_too_many_and_too_few` | FM-02, FM-03 |
| REQ-05 | Everyday image faults do not ruin the result. | Largest loss of mean F1 over all eight faults at level 2. At most 0.10 | 0.042 ✅ met | `test_degrade.py::test_each_level_changes_the_image_more` | FM-04, FM-05, FM-06, FM-07, FM-08, FM-09, FM-10, FM-11 |
| REQ-06 | A wrong result does not leave quietly. | Share of failed results that the quality gate stops. At least 90% | 87.5% ❌ not met | `test_pipeline.py::test_ruined_images_are_stopped_and_their_numbers_withheld`<br>`test_pipeline.py::test_one_tree_by_hand`<br>`test_pipeline.py::test_limit_catches_at_least_the_wanted_share` | FM-04, FM-05, FM-06, FM-07, FM-08, FM-09, FM-10, FM-11 |
| REQ-07 | The gate does not annoy people until they switch it off. | Share of good results that the quality gate stops by mistake. At most 10% | 30.5% ❌ not met | `test_pipeline.py::test_most_untouched_images_are_released` | FM-12 |
| REQ-08 | The same image gives the same answer. | Share of repeated runs with a bit-identical result. At least 100% | 100.0% ✅ met | `test_pipeline.py::test_same_image_same_answer` | FM-13 |
| REQ-09 | The answer arrives while the person is still at the bench. | 95th percentile of time per image on a CPU. At most 2.00 | 0.529 s ✅ met | `test_pipeline.py::test_one_image_takes_less_than_two_seconds` | FM-14 |
| REQ-10 | The ruler itself is right. | Largest area error on drawn phantoms with known size. At most 2% | 45.8% ❌ not met | `test_segment.py::test_every_disc_is_found` | FM-15 |
| REQ-11 | A result can be traced back months later. | Share of records that hold image hash, model hash, version, method, gate decision and research-use label. At least 100% | 100.0% ✅ met | `test_pipeline.py::test_record_is_complete_and_can_be_stored`<br>`test_pipeline.py::test_one_changed_pixel_gives_another_image_hash` | FM-13, FM-16 |
| REQ-12 | A slowly ageing lamp is noticed before the results go wrong. | Share of simulated ageing runs where the drift warning comes before the first failed result. At least 90% | 100.0% ✅ met | `test_drift.py::test_slow_slide_is_noticed` | FM-07 |
| REQ-13 | The drift warning stays quiet when nothing drifts. | Share of stable runs with a false drift warning. At most 5% | 7.8% ❌ not met | `test_drift.py::test_stable_values_stay_quiet` | FM-12 |
