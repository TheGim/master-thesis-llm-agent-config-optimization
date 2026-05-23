#!/usr/bin/env python3
"""Validate generated evaluation outputs for chapter 6 readiness."""

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REQUIRED_FILES = [
    "iterations.csv",
    "run_metrics.csv",
    "baselines.csv",
    "baseline_comparisons.csv",
    "statistical_input.csv",
    "statistical_input_manifest.json",
    "statistics_ff1_tests.csv",
    "statistics_ff1_descriptive.csv",
    "statistics_ff1_manifest.json",
    "statistics_ff2_descriptive.csv",
    "statistics_ff2_manifest.json",
    "statistics_ff3_tests.csv",
    "statistics_ff3_descriptive.csv",
    "statistics_ff3_manifest.json",
    "statistics_all_tests.csv",
    "statistics_holm_corrected.csv",
    "statistics_summary_manifest.json",
]

EXPECTED_TARGETS = {"libvpx", "nginx", "postgresql"}
EXPECTED_LOAD_SCENARIOS = {"idle", "moderate", "high"}
EXPECTED_CONDITIONS = {"no_pm", "pm"}
EXPECTED_PARTIAL_RUN = "postgresql_high_run_09_mod_with_pm"


def safe_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value != 0
    if isinstance(value, str):
        stripped = value.strip().lower()
        if stripped in {"true", "1", "yes", "y"}:
            return True
        if stripped in {"false", "0", "no", "n"}:
            return False
    return None


def safe_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.lower() in {"", "na", "n/a", "nan", "null", "none"}:
            return None
        try:
            return float(stripped)
        except ValueError:
            return None
    return None


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
        handle.write("\n")


def file_metadata(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def collect_metadata(paths: list[Path]) -> dict[str, dict[str, Any]]:
    return {str(path): file_metadata(path) for path in paths if path.exists()}


class ConsistencyChecker:
    def __init__(self) -> None:
        self.checks_passed = 0
        self.warnings: list[str] = []
        self.errors: list[str] = []
        self.check_rows: list[tuple[str, str, str]] = []

    def check(self, condition: bool, message: str) -> None:
        if condition:
            self.checks_passed += 1
            self.check_rows.append(("PASS", message, ""))
        else:
            self.errors.append(message)
            self.check_rows.append(("FAIL", message, "error"))

    def warn(self, message: str) -> None:
        self.warnings.append(message)
        self.check_rows.append(("WARN", message, "warning"))


def csv_run_ids(rows: list[dict[str, str]]) -> set[str]:
    return {row.get("run_id", "") for row in rows if row.get("run_id", "")}


def bool_count(rows: list[dict[str, str]], column: str, expected: bool = True) -> int:
    return sum(1 for row in rows if safe_bool(row.get(column)) is expected)


def row_count_by_key(rows: list[dict[str, str]], columns: tuple[str, ...]) -> dict[tuple[str, ...], int]:
    counts: dict[tuple[str, ...], int] = {}
    for row in rows:
        key = tuple(row.get(column, "") for column in columns)
        counts[key] = counts.get(key, 0) + 1
    return counts


def string_set(rows: list[dict[str, str]], column: str) -> set[str]:
    return {row.get(column, "") for row in rows if row.get(column, "")}


def manifest_warnings_empty(manifest: dict[str, Any]) -> bool:
    return manifest.get("validation_warnings", []) == []


def count_holm_significant(rows: list[dict[str, str]], family: str) -> int:
    return sum(
        1
        for row in rows
        if row.get("correction_family") == family and safe_bool(row.get("significant_holm")) is True
    )


def numeric_column_for_all(rows: list[dict[str, str]], column: str) -> bool:
    return all(safe_float(row.get(column)) is not None for row in rows)


def h3b_combinations(rows: list[dict[str, str]]) -> set[tuple[str, str]]:
    return {
        (row.get("target", ""), row.get("load_scenario", ""))
        for row in rows
        if row.get("hypothesis") == "H3b"
        and row.get("metric") == "Y_final"
        and row.get("scope") == "by_target_load_scenario"
    }


def make_report(manifest: dict[str, Any], check_rows: list[tuple[str, str, str]]) -> str:
    status = manifest["overall_status"]
    lines = [
        "# Evaluation Consistency Report",
        "",
        "## Overall Status",
        "",
        f"- Status: {status}",
        f"- Checks passed: {manifest['checks_passed']}",
        f"- Warnings: {manifest['warnings_count']}",
        f"- Errors: {manifest['errors_count']}",
        f"- All checked input files unchanged: {'yes' if manifest['input_files_unchanged'] else 'no'}",
        f"- Ready for chapter 6: {'yes' if manifest['ready_for_chapter_6'] else 'no'}",
        "",
        "## Core Data Consistency",
        "",
    ]
    for key, value in manifest["row_counts"].items():
        lines.append(f"- {key}: {value} rows")
    for key, value in manifest["unique_run_id_counts"].items():
        lines.append(f"- {key}: {value} unique run_id values")
    for key, value in manifest["run_id_set_matches"].items():
        lines.append(f"- {key}: {'yes' if value else 'no'}")

    matrix = manifest["experiment_matrix"]
    lines.extend(
        [
            "",
            "## Experiment Matrix Consistency",
            "",
            f"- Targets: {', '.join(matrix['targets'])}",
            f"- Load scenarios: {', '.join(matrix['load_scenarios'])}",
            f"- Conditions: {', '.join(matrix['conditions'])}",
            f"- Expected matrix size: {matrix['expected_total']}",
            f"- Groups with exactly 5 runs: {matrix['groups_with_exactly_5_runs']}",
            "",
            "## valid_for Flags And Partial Run Handling",
            "",
            f"- valid_for counts: {manifest['valid_for_counts']}",
            f"- run_status counts: {manifest['run_status_counts']}",
            f"- partial runs: {', '.join(manifest['partial_runs']) if manifest['partial_runs'] else '(none)'}",
            "",
            "## FF1 Output Consistency",
            "",
            f"- {manifest['ff1_summary']}",
            "",
            "## FF2 Output Consistency",
            "",
            f"- {manifest['ff2_summary']}",
            "",
            "## FF3 Output Consistency",
            "",
            f"- {manifest['ff3_summary']}",
            "",
            "## Combined Statistics And Holm Consistency",
            "",
            f"- {manifest['combined_statistics_summary']}",
            "",
            "## Input Immutability Check",
            "",
            f"- All checked input files unchanged: {'yes' if manifest['input_files_unchanged'] else 'no'}",
            "",
            "## Warnings And Errors",
            "",
        ]
    )
    if manifest["warnings"]:
        lines.append("### Warnings")
        for warning in manifest["warnings"]:
            lines.append(f"- {warning}")
        lines.append("")
    if manifest["errors"]:
        lines.append("### Errors")
        for error in manifest["errors"]:
            lines.append(f"- {error}")
        lines.append("")
    if not manifest["warnings"] and not manifest["errors"]:
        lines.append("- No warnings or errors.")
        lines.append("")

    lines.extend(["## Check Log", "", "| status | check | kind |", "|---|---|---|"])
    for status_value, message, kind in check_rows:
        lines.append(f"| {status_value} | {message} | {kind} |")
    lines.append("")
    return "\n".join(lines)


def run_consistency_check(
    *,
    out_dir: Path,
    report_path: Path,
    manifest_path: Path,
    strict: bool,
) -> dict[str, Any]:
    checker = ConsistencyChecker()
    input_paths = [out_dir / name for name in REQUIRED_FILES]
    checked_files: dict[str, dict[str, Any]] = {}
    before_metadata: dict[str, dict[str, Any]] = {}

    for path in input_paths:
        exists = path.exists()
        checker.check(exists, f"{path.name} exists")
        if exists:
            try:
                before_metadata[str(path)] = file_metadata(path)
                checked_files[str(path)] = before_metadata[str(path)].copy()
            except OSError as error:
                checker.check(False, f"{path.name} metadata could not be read: {error}")

    csv_data: dict[str, list[dict[str, str]]] = {}
    json_data: dict[str, dict[str, Any]] = {}
    for name in REQUIRED_FILES:
        path = out_dir / name
        if not path.exists():
            continue
        try:
            if path.suffix == ".csv":
                csv_data[name] = read_csv_rows(path)
            elif path.suffix == ".json":
                json_data[name] = read_json(path)
        except (OSError, json.JSONDecodeError, csv.Error) as error:
            checker.check(False, f"{name} could not be read: {error}")

    iterations = csv_data.get("iterations.csv", [])
    run_metrics = csv_data.get("run_metrics.csv", [])
    baseline_comparisons = csv_data.get("baseline_comparisons.csv", [])
    statistical_input = csv_data.get("statistical_input.csv", [])
    ff1_tests = csv_data.get("statistics_ff1_tests.csv", [])
    ff1_desc = csv_data.get("statistics_ff1_descriptive.csv", [])
    ff2_desc = csv_data.get("statistics_ff2_descriptive.csv", [])
    ff3_tests = csv_data.get("statistics_ff3_tests.csv", [])
    ff3_desc = csv_data.get("statistics_ff3_descriptive.csv", [])
    holm_rows = csv_data.get("statistics_holm_corrected.csv", [])

    row_counts = {
        "iterations.csv": len(iterations),
        "run_metrics.csv": len(run_metrics),
        "baseline_comparisons.csv": len(baseline_comparisons),
        "statistical_input.csv": len(statistical_input),
        "statistics_ff1_descriptive.csv": len(ff1_desc),
        "statistics_ff2_descriptive.csv": len(ff2_desc),
        "statistics_ff3_descriptive.csv": len(ff3_desc),
        "statistics_holm_corrected.csv": len(holm_rows),
    }
    unique_run_id_counts = {
        "run_metrics.csv": len(csv_run_ids(run_metrics)),
        "baseline_comparisons.csv": len(csv_run_ids(baseline_comparisons)),
        "statistical_input.csv": len(csv_run_ids(statistical_input)),
    }
    run_id_set_matches = {
        "run_metrics_matches_statistical_input": csv_run_ids(run_metrics) == csv_run_ids(statistical_input),
        "baseline_comparisons_matches_statistical_input": csv_run_ids(baseline_comparisons)
        == csv_run_ids(statistical_input),
    }

    checker.check(len(statistical_input) == 90, "statistical_input.csv has 90 rows")
    checker.check(len(run_metrics) == 90, "run_metrics.csv has 90 rows")
    checker.check(len(baseline_comparisons) == 90, "baseline_comparisons.csv has 90 rows")
    checker.check(unique_run_id_counts["statistical_input.csv"] == 90, "statistical_input.csv has 90 unique run_id values")
    checker.check(unique_run_id_counts["run_metrics.csv"] == 90, "run_metrics.csv has 90 unique run_id values")
    checker.check(
        unique_run_id_counts["baseline_comparisons.csv"] == 90,
        "baseline_comparisons.csv has 90 unique run_id values",
    )
    checker.check(run_id_set_matches["run_metrics_matches_statistical_input"], "run_metrics run_id set matches statistical_input")
    checker.check(
        run_id_set_matches["baseline_comparisons_matches_statistical_input"],
        "baseline_comparisons run_id set matches statistical_input",
    )

    targets = sorted(string_set(statistical_input, "target"))
    load_scenarios = sorted(string_set(statistical_input, "load_scenario"))
    conditions = sorted(string_set(statistical_input, "condition"))
    checker.check(set(targets) == EXPECTED_TARGETS, "targets are exactly libvpx, nginx, postgresql")
    checker.check(set(load_scenarios) == EXPECTED_LOAD_SCENARIOS, "load_scenarios are exactly idle, moderate, high")
    checker.check(set(conditions) == EXPECTED_CONDITIONS, "conditions are exactly no_pm, pm")

    group_counts = row_count_by_key(statistical_input, ("target", "load_scenario", "condition"))
    expected_groups = {
        (target, load_scenario, condition)
        for target in EXPECTED_TARGETS
        for load_scenario in EXPECTED_LOAD_SCENARIOS
        for condition in EXPECTED_CONDITIONS
    }
    groups_with_exactly_5 = sum(1 for group in expected_groups if group_counts.get(group) == 5)
    checker.check(
        groups_with_exactly_5 == len(expected_groups) and len(statistical_input) == 90,
        "each target/load_scenario/condition group has exactly 5 runs",
    )
    checker.check(len(expected_groups) * 5 == 90, "expected total matrix size is 3 x 3 x 2 x 5 = 90")

    valid_for_counts = {
        "valid_for_ff1": bool_count(statistical_input, "valid_for_ff1"),
        "valid_for_ff2": bool_count(statistical_input, "valid_for_ff2"),
        "valid_for_ff3_delta": bool_count(statistical_input, "valid_for_ff3_delta"),
    }
    run_status_counts = {
        "complete": sum(1 for row in statistical_input if row.get("run_status") == "complete"),
        "partial": sum(1 for row in statistical_input if row.get("run_status") == "partial"),
        "failed": sum(1 for row in statistical_input if row.get("run_status") == "failed"),
    }
    partial_runs = sorted(row.get("run_id", "") for row in statistical_input if row.get("run_status") == "partial")
    partial_row = next((row for row in statistical_input if row.get("run_id") == EXPECTED_PARTIAL_RUN), None)
    checker.check(valid_for_counts["valid_for_ff1"] == 90, "valid_for_ff1 count equals 90")
    checker.check(valid_for_counts["valid_for_ff2"] == 90, "valid_for_ff2 count equals 90")
    checker.check(valid_for_counts["valid_for_ff3_delta"] == 89, "valid_for_ff3_delta count equals 89")
    checker.check(run_status_counts == {"complete": 89, "partial": 1, "failed": 0}, "run_status counts are complete=89, partial=1, failed=0")
    checker.check(partial_runs == [EXPECTED_PARTIAL_RUN], "partial run list contains exactly postgresql_high_run_09_mod_with_pm")
    checker.check(partial_row is not None and safe_bool(partial_row.get("valid_for_ff1")) is True, "partial run has valid_for_ff1=true")
    checker.check(partial_row is not None and safe_bool(partial_row.get("valid_for_ff2")) is True, "partial run has valid_for_ff2=true")
    checker.check(
        partial_row is not None and safe_bool(partial_row.get("valid_for_ff3_delta")) is False,
        "partial run has valid_for_ff3_delta=false",
    )
    checker.check(partial_row is not None and partial_row.get("run_status") == "partial", "partial run has run_status=partial")

    ff1_manifest = json_data.get("statistics_ff1_manifest.json", {})
    h1_rows = [row for row in ff1_tests if row.get("hypothesis") == "H1"]
    checker.check(ff1_manifest.get("valid_for_ff1_rows") == 90, "FF1 valid_for_ff1_rows equals 90")
    checker.check(ff1_manifest.get("success_within_3_iterations_successes") == 90, "FF1 successes within 3 iterations equals 90")
    checker.check(safe_float(ff1_manifest.get("success_within_3_iterations_rate")) == 1.0, "FF1 success_within_3_iterations_rate equals 1.0")
    checker.check(len(ff1_desc) == 9, "statistics_ff1_descriptive.csv has 9 rows")
    checker.check(bool(h1_rows), "statistics_ff1_tests.csv has at least one H1 row")
    checker.check(bool(h1_rows) and h1_rows[0].get("test_status") == "performed", "H1 row has test_status=performed")
    checker.check(bool(h1_rows) and safe_float(h1_rows[0].get("p_value")) is not None, "H1 row has numeric p_value")
    checker.check(manifest_warnings_empty(ff1_manifest), "FF1 manifest validation_warnings is empty")

    ff2_manifest = json_data.get("statistics_ff2_manifest.json", {})
    ff2_columns = set(ff2_desc[0].keys()) if ff2_desc else set()
    checker.check(ff2_manifest.get("valid_for_ff2_rows") == 90, "FF2 valid_for_ff2_rows equals 90")
    checker.check(ff2_manifest.get("descriptive_rows") == 36, "FF2 descriptive_rows equals 36")
    checker.check(ff2_manifest.get("no_significance_tests") is True, "FF2 no_significance_tests is true")
    checker.check(ff2_manifest.get("libraries_used") == [], "FF2 libraries_used is empty")
    checker.check(len(ff2_desc) == 36, "statistics_ff2_descriptive.csv has 36 rows")
    checker.check("p_value" not in ff2_columns, "statistics_ff2_descriptive.csv does not contain p_value")
    checker.check("significant_holm" not in ff2_columns, "statistics_ff2_descriptive.csv does not contain significant_holm")
    checker.check(manifest_warnings_empty(ff2_manifest), "FF2 manifest validation_warnings is empty")

    ff3_manifest = json_data.get("statistics_ff3_manifest.json", {})
    h3a_rows = [
        row
        for row in ff3_tests
        if row.get("hypothesis") == "H3a" and row.get("test_status") == "descriptive_only"
    ]
    expected_h3b_combinations = {
        (target, load_scenario)
        for target in EXPECTED_TARGETS
        for load_scenario in EXPECTED_LOAD_SCENARIOS
    }
    checker.check(ff3_manifest.get("total_rows") == 90, "FF3 total_rows equals 90")
    checker.check(ff3_manifest.get("complete_runs") == 89, "FF3 complete_runs equals 89")
    checker.check(ff3_manifest.get("partial_run_count") == 1, "FF3 partial_run_count equals 1")
    checker.check(ff3_manifest.get("valid_for_ff3_delta_rows") == 89, "FF3 valid_for_ff3_delta_rows equals 89")
    checker.check(ff3_manifest.get("descriptive_rows") == 36, "FF3 descriptive_rows equals 36")
    checker.check(ff3_manifest.get("h3b_test_rows") == 9, "FF3 h3b_test_rows equals 9")
    checker.check(len(ff3_desc) == 36, "statistics_ff3_descriptive.csv has 36 rows")
    checker.check(bool(h3a_rows), "statistics_ff3_tests.csv has a H3a descriptive_only row")
    checker.check(
        h3b_combinations(ff3_tests) == expected_h3b_combinations,
        "statistics_ff3_tests.csv has H3b Y_final rows for all 9 target/load_scenario combinations",
    )
    checker.check(manifest_warnings_empty(ff3_manifest), "FF3 manifest validation_warnings is empty")

    combined_manifest = json_data.get("statistics_summary_manifest.json", {})
    correction_families = set(combined_manifest.get("correction_families", []))
    holm_families = {row.get("correction_family", "") for row in holm_rows}
    checker.check(correction_families == {"FF1", "FF3"}, "correction_families are exactly FF1 and FF3")
    checker.check("FF2" not in correction_families, "FF2 is excluded from Holm correction")
    checker.check(combined_manifest.get("ff2_excluded_from_holm") is True, "ff2_excluded_from_holm is true")
    checker.check(combined_manifest.get("holm_corrected_rows") == len(holm_rows), "holm_corrected_rows equals statistics_holm_corrected.csv rows")
    checker.check(holm_families <= {"FF1", "FF3"}, "all Holm rows have correction_family FF1 or FF3")
    checker.check(all(row.get("research_question") != "FF2" for row in holm_rows), "no Holm row has research_question FF2")
    checker.check(
        all(not str(row.get("test_status", "")).startswith("skipped") for row in holm_rows),
        "no skipped rows are included in statistics_holm_corrected.csv",
    )
    checker.check(
        all(row.get("test_status") != "descriptive_only" for row in holm_rows),
        "no descriptive_only rows are included in statistics_holm_corrected.csv",
    )
    checker.check(numeric_column_for_all(holm_rows, "raw_p_value"), "statistics_holm_corrected.csv contains only numeric raw_p_value")
    checker.check(combined_manifest.get("significant_holm_count") == 1, "significant_holm_count equals 1")
    checker.check(count_holm_significant(holm_rows, "FF1") == 1, "FF1 significant_holm count equals 1")
    checker.check(count_holm_significant(holm_rows, "FF3") == 0, "FF3 significant_holm count equals 0")
    checker.check(manifest_warnings_empty(combined_manifest), "combined manifest validation_warnings is empty")

    after_metadata = collect_metadata(input_paths)
    input_files_unchanged = before_metadata == after_metadata
    checker.check(input_files_unchanged, "all checked input files are unchanged")

    ready_for_chapter_6 = (
        not checker.errors
        and input_files_unchanged
        and len(statistical_input) == 90
        and valid_for_counts["valid_for_ff1"] == 90
        and valid_for_counts["valid_for_ff2"] == 90
        and valid_for_counts["valid_for_ff3_delta"] == 89
        and ff2_manifest.get("no_significance_tests") is True
        and holm_families <= {"FF1", "FF3"}
        and combined_manifest.get("significant_holm_count") == 1
    )
    overall_status = "PASS" if not checker.errors else "FAIL"
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "out_dir": str(out_dir),
        "report_path": str(report_path),
        "strict_mode": strict,
        "overall_status": overall_status,
        "checks_passed": checker.checks_passed,
        "warnings_count": len(checker.warnings),
        "errors_count": len(checker.errors),
        "warnings": checker.warnings,
        "errors": checker.errors,
        "checked_files": checked_files,
        "input_files_unchanged": input_files_unchanged,
        "row_counts": row_counts,
        "unique_run_id_counts": unique_run_id_counts,
        "run_id_set_matches": run_id_set_matches,
        "experiment_matrix": {
            "targets": targets,
            "load_scenarios": load_scenarios,
            "conditions": conditions,
            "expected_total": 90,
            "groups_with_exactly_5_runs": groups_with_exactly_5,
            "group_counts": {"|".join(key): value for key, value in sorted(group_counts.items())},
        },
        "valid_for_counts": valid_for_counts,
        "run_status_counts": run_status_counts,
        "partial_runs": partial_runs,
        "ff1_summary": {
            "valid_for_ff1_rows": ff1_manifest.get("valid_for_ff1_rows"),
            "success_within_3_iterations_successes": ff1_manifest.get(
                "success_within_3_iterations_successes"
            ),
            "success_within_3_iterations_rate": ff1_manifest.get(
                "success_within_3_iterations_rate"
            ),
            "descriptive_rows": len(ff1_desc),
            "h1_rows": len(h1_rows),
        },
        "ff2_summary": {
            "valid_for_ff2_rows": ff2_manifest.get("valid_for_ff2_rows"),
            "descriptive_rows": len(ff2_desc),
            "no_significance_tests": ff2_manifest.get("no_significance_tests"),
            "libraries_used": ff2_manifest.get("libraries_used"),
        },
        "ff3_summary": {
            "total_rows": ff3_manifest.get("total_rows"),
            "complete_runs": ff3_manifest.get("complete_runs"),
            "partial_run_count": ff3_manifest.get("partial_run_count"),
            "valid_for_ff3_delta_rows": ff3_manifest.get("valid_for_ff3_delta_rows"),
            "descriptive_rows": len(ff3_desc),
            "h3b_test_rows": ff3_manifest.get("h3b_test_rows"),
        },
        "combined_statistics_summary": {
            "correction_families": sorted(correction_families),
            "ff2_excluded_from_holm": combined_manifest.get("ff2_excluded_from_holm"),
            "holm_corrected_rows": combined_manifest.get("holm_corrected_rows"),
            "significant_holm_count": combined_manifest.get("significant_holm_count"),
            "ff1_significant_holm_count": count_holm_significant(holm_rows, "FF1"),
            "ff3_significant_holm_count": count_holm_significant(holm_rows, "FF3"),
        },
        "ready_for_chapter_6": ready_for_chapter_6,
    }

    report = make_report(manifest, checker.check_rows)
    write_text(report_path, report)
    write_json(manifest_path, manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check evaluation output consistency.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory containing evaluation outputs")
    parser.add_argument("--report", type=Path, required=True, help="Path to write Markdown consistency report")
    parser.add_argument("--manifest", type=Path, required=True, help="Path to write JSON consistency manifest")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero when errors are found")
    args = parser.parse_args(argv)

    try:
        manifest = run_consistency_check(
            out_dir=args.out_dir,
            report_path=args.report,
            manifest_path=args.manifest,
            strict=args.strict,
        )
    except OSError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print(f"Overall status: {manifest['overall_status']}")
    print(f"Checks passed: {manifest['checks_passed']}")
    print(f"Warnings: {manifest['warnings_count']}")
    print(f"Errors: {manifest['errors_count']}")
    print(f"Ready for chapter 6: {str(manifest['ready_for_chapter_6']).lower()}")
    print(f"Report: {args.report}")
    print(f"Manifest: {args.manifest}")
    if args.strict and manifest["errors_count"] > 0:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
