#!/usr/bin/env python3
"""Combine FF1/FF3 test rows and apply Holm correction by research question."""

import argparse
import csv
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from statsmodels.stats.multitest import multipletests


REQUIRED_COLUMNS = [
    "research_question",
    "hypothesis",
    "test_family",
    "metric",
    "scope",
    "comparison",
    "group_a",
    "group_b",
    "n",
    "n_a",
    "n_b",
    "statistic",
    "estimate",
    "p_value",
    "alpha",
    "significant_uncorrected",
    "effect_size",
    "effect_size_method",
    "test_status",
    "method",
    "library",
    "notes",
]

ADDED_COLUMNS = [
    "source_file",
    "correction_family",
    "included_in_holm",
    "raw_p_value",
    "holm_adjusted_p_value",
    "significant_holm",
    "holm_method",
    "holm_note",
]

HOLM_COLUMNS = [
    "correction_family",
    "research_question",
    "hypothesis",
    "test_family",
    "metric",
    "scope",
    "comparison",
    "target",
    "load_scenario",
    "group_a",
    "group_b",
    "n",
    "n_a",
    "n_b",
    "raw_p_value",
    "holm_adjusted_p_value",
    "alpha",
    "significant_uncorrected",
    "significant_holm",
    "statistic",
    "estimate",
    "effect_size",
    "effect_size_method",
    "method",
    "library",
    "source_file",
    "notes",
]

HOLM_METHOD = "Holm-Bonferroni via statsmodels.stats.multitest.multipletests"
DEFAULT_ALPHA = 0.05


def safe_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, int | float):
        parsed = float(value)
    elif isinstance(value, str):
        stripped = value.strip()
        if stripped.lower() in {"", "na", "n/a", "nan", "null", "none"}:
            return None
        try:
            parsed = float(stripped)
        except ValueError:
            return None
    else:
        return None
    return parsed if math.isfinite(parsed) else None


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


def format_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        return f"{value:.12g}"
    return str(value)


def read_csv_rows(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    if not path.exists():
        raise ValueError(f"Input file not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        missing = [column for column in REQUIRED_COLUMNS if column not in fieldnames]
        if missing:
            raise ValueError(f"Missing required columns in {path}: {', '.join(missing)}")
        return list(reader), fieldnames


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: format_value(row.get(column, "")) for column in columns})


def read_json(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    if not path.exists():
        raise ValueError(f"FF2 manifest not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
        handle.write("\n")


def write_markdown(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write(content)


def effective_alpha(row: dict[str, Any]) -> float:
    parsed = safe_float(row.get("alpha"))
    return parsed if parsed is not None else DEFAULT_ALPHA


def significant_uncorrected(row: dict[str, Any]) -> bool:
    parsed = safe_bool(row.get("significant_uncorrected"))
    if parsed is not None:
        return parsed
    raw_p_value = safe_float(row.get("raw_p_value"))
    return raw_p_value is not None and raw_p_value < effective_alpha(row)


def combined_fieldnames(ff1_fields: list[str], ff3_fields: list[str]) -> list[str]:
    columns: list[str] = []
    for column in ff1_fields + ff3_fields + ADDED_COLUMNS:
        if column not in columns:
            columns.append(column)
    return columns


def load_test_rows(ff1_path: Path, ff3_path: Path) -> tuple[list[dict[str, Any]], list[str], int, int]:
    ff1_rows, ff1_fields = read_csv_rows(ff1_path)
    ff3_rows, ff3_fields = read_csv_rows(ff3_path)
    columns = combined_fieldnames(ff1_fields, ff3_fields)
    output_rows: list[dict[str, Any]] = []

    for source_path, rows in [(ff1_path, ff1_rows), (ff3_path, ff3_rows)]:
        for row in rows:
            output_row = {column: row.get(column, "") for column in columns}
            output_row["source_file"] = str(source_path)
            output_rows.append(output_row)
    return output_rows, columns, len(ff1_rows), len(ff3_rows)


def mark_holm_inclusion(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        research_question = row.get("research_question", "")
        test_status = row.get("test_status", "")
        raw_p_value = safe_float(row.get("p_value"))
        row["raw_p_value"] = raw_p_value
        row["correction_family"] = research_question if research_question in {"FF1", "FF3"} else ""

        if test_status != "performed":
            row["included_in_holm"] = False
            row["holm_note"] = f"Excluded from Holm correction because test_status is {test_status}."
            continue
        if raw_p_value is None:
            raise ValueError(
                "Performed row has missing or non-numeric p_value: "
                f"{research_question} {row.get('hypothesis', '')} {row.get('metric', '')}"
            )
        if research_question not in {"FF1", "FF3"}:
            row["included_in_holm"] = False
            row["holm_note"] = f"Excluded because research_question is {research_question}."
            continue

        row["included_in_holm"] = True
        row["holm_method"] = HOLM_METHOD
        row["holm_note"] = f"Included in {research_question} Holm correction family."
        if not row.get("alpha"):
            row["alpha"] = DEFAULT_ALPHA


def apply_holm(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    included_rows = [row for row in rows if row.get("included_in_holm") is True]
    if not included_rows:
        raise ValueError("No performed FF1/FF3 tests with numeric p-values are available for Holm correction")

    families = sorted({row["correction_family"] for row in included_rows})
    if "FF2" in families:
        raise ValueError("FF2 must not be included in Holm correction families")

    for family in families:
        family_rows = [row for row in included_rows if row["correction_family"] == family]
        p_values = [float(row["raw_p_value"]) for row in family_rows]
        alpha = DEFAULT_ALPHA
        rejected, adjusted, _, _ = multipletests(p_values, alpha=alpha, method="holm")
        for row, reject, adjusted_p_value in zip(family_rows, rejected, adjusted, strict=True):
            row["holm_adjusted_p_value"] = float(adjusted_p_value)
            row["significant_holm"] = bool(reject)
            row["holm_method"] = HOLM_METHOD

    return included_rows


def holm_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row.get("correction_family", ""),
        safe_float(row.get("holm_adjusted_p_value")) if safe_float(row.get("holm_adjusted_p_value")) is not None else math.inf,
        safe_float(row.get("raw_p_value")) if safe_float(row.get("raw_p_value")) is not None else math.inf,
        row.get("research_question", ""),
        row.get("hypothesis", ""),
        row.get("metric", ""),
        row.get("target", ""),
        row.get("load_scenario", ""),
    )


def family_summaries(included_rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    summaries: dict[str, dict[str, Any]] = {}
    for family in ["FF1", "FF3"]:
        family_rows = [row for row in included_rows if row.get("correction_family") == family]
        raw_values = [safe_float(row.get("raw_p_value")) for row in family_rows]
        adjusted_values = [safe_float(row.get("holm_adjusted_p_value")) for row in family_rows]
        raw_values = [value for value in raw_values if value is not None]
        adjusted_values = [value for value in adjusted_values if value is not None]
        summaries[family] = {
            "included_tests": len(family_rows),
            "significant_uncorrected": sum(1 for row in family_rows if significant_uncorrected(row)),
            "significant_holm": sum(1 for row in family_rows if safe_bool(row.get("significant_holm")) is True),
            "min_raw_p_value": min(raw_values) if raw_values else None,
            "min_holm_adjusted_p_value": min(adjusted_values) if adjusted_values else None,
        }
    return summaries


def count_status(rows: list[dict[str, Any]], status: str) -> int:
    return sum(1 for row in rows if row.get("test_status") == status)


def count_skipped(rows: list[dict[str, Any]]) -> int:
    return sum(1 for row in rows if str(row.get("test_status", "")).startswith("skipped"))


def h1_holm_status(included_rows: list[dict[str, Any]]) -> str:
    h1_rows = [
        row
        for row in included_rows
        if row.get("research_question") == "FF1" and row.get("hypothesis") == "H1"
    ]
    if not h1_rows:
        return "H1 was not included in Holm correction."
    row = h1_rows[0]
    if safe_bool(row.get("significant_holm")) is True:
        return (
            "H1 remains significant after Holm correction "
            f"(raw p={format_value(row.get('raw_p_value'))}, adjusted p={format_value(row.get('holm_adjusted_p_value'))})."
        )
    return (
        "H1 does not remain significant after Holm correction "
        f"(raw p={format_value(row.get('raw_p_value'))}, adjusted p={format_value(row.get('holm_adjusted_p_value'))})."
    )


def h3b_holm_count(included_rows: list[dict[str, Any]]) -> int:
    return sum(
        1
        for row in included_rows
        if row.get("research_question") == "FF3"
        and row.get("hypothesis") == "H3b"
        and row.get("metric") == "Y_final"
        and safe_bool(row.get("significant_holm")) is True
    )


def ff3_significant_by_family(included_rows: list[dict[str, Any]], test_family: str) -> int:
    return sum(
        1
        for row in included_rows
        if row.get("research_question") == "FF3"
        and row.get("test_family") == test_family
        and safe_bool(row.get("significant_holm")) is True
    )


def md_number(value: Any) -> str:
    parsed = safe_float(value)
    if parsed is None:
        return ""
    return f"{parsed:.3g}"


def summary_markdown(
    *,
    all_rows: list[dict[str, Any]],
    included_rows: list[dict[str, Any]],
    ff1_rows_read: int,
    ff3_rows_read: int,
    summaries: dict[str, dict[str, Any]],
    ff2_manifest: dict[str, Any],
) -> str:
    performed_rows = count_status(all_rows, "performed")
    skipped_rows = count_skipped(all_rows)
    descriptive_only_rows = count_status(all_rows, "descriptive_only")
    total_significant_holm = sum(summary["significant_holm"] for summary in summaries.values())
    ff2_reason = ff2_manifest.get(
        "reason_no_significance_tests",
        "FF2 contains descriptive comparisons only and has no significance tests.",
    )
    ff2_no_tests = ff2_manifest.get("no_significance_tests", True)

    lines = [
        "# Overall Statistics Summary",
        "",
        "Holm correction is applied only to performed FF1 and FF3 tests with numeric p-values. FF2 is excluded because it is descriptive only. Skipped and descriptive-only rows are not corrected. Raw and Holm-corrected p-values are both reported.",
        "",
        "## Dataset And Test Overview",
        "",
        f"- FF1 rows read: {ff1_rows_read}",
        f"- FF3 rows read: {ff3_rows_read}",
        f"- Total test rows: {len(all_rows)}",
        f"- Performed tests: {performed_rows}",
        f"- Skipped tests: {skipped_rows}",
        f"- Descriptive-only rows: {descriptive_only_rows}",
        f"- Holm-corrected tests: {len(included_rows)}",
        "",
        "## Holm Families",
        "",
        "| correction_family | included tests | significant uncorrected | significant after Holm | smallest raw p-value | smallest Holm-adjusted p-value |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for family in ["FF1", "FF3"]:
        summary = summaries[family]
        lines.append(
            f"| {family} | {summary['included_tests']} | {summary['significant_uncorrected']} | "
            f"{summary['significant_holm']} | {md_number(summary['min_raw_p_value'])} | "
            f"{md_number(summary['min_holm_adjusted_p_value'])} |"
        )

    lines.extend(
        [
            "",
            "## FF1 Final Significance",
            "",
            f"- {h1_holm_status(included_rows)}",
            "- FF1 recovery/debugging effort tests should be interpreted cautiously when rows are skipped or remain non-significant; non-significant results are not evidence of no effect.",
            "",
            "## FF3 Final Significance",
            "",
            f"- H3b Y_final PM-vs-NoPM tests significant after Holm correction: {h3b_holm_count(included_rows)}.",
            f"- Convergence behavior tests significant after Holm correction: {ff3_significant_by_family(included_rows, 'FF3_convergence_behavior')}.",
            f"- Adaptivity metric tests significant after Holm correction: {ff3_significant_by_family(included_rows, 'FF3_adaptivity')}.",
            "- Raw p-values such as 0.0595 are not significant after Holm unless the adjusted p-values support that decision.",
            "- Non-significant tests are not interpreted as proof of no effect.",
            "",
            "## FF2 Note",
            "",
            f"- FF2 was evaluated descriptively only: {str(ff2_no_tests).lower()}.",
            f"- Reason: {ff2_reason}",
            "",
            "## Interpretation Caution",
            "",
            "- Small sample size limits inference.",
            "- Exact tests avoid normality assumptions.",
            "- Non-significant results may reflect limited power.",
            "- Direction, effect size, and consistency across target/load_scenario remain important.",
            f"- Significant Holm-corrected tests overall: {total_significant_holm}.",
            "",
        ]
    )
    return "\n".join(lines)


def run_combined_statistics(
    *,
    ff1_tests_path: Path,
    ff3_tests_path: Path,
    ff2_manifest_path: Path | None,
    all_tests_output_path: Path,
    holm_output_path: Path,
    summary_output_path: Path,
    manifest_path: Path,
) -> dict[str, Any]:
    all_rows, all_columns, ff1_rows_read, ff3_rows_read = load_test_rows(ff1_tests_path, ff3_tests_path)
    ff2_manifest = read_json(ff2_manifest_path)

    mark_holm_inclusion(all_rows)
    included_rows = apply_holm(all_rows)
    included_rows_sorted = sorted(included_rows, key=holm_sort_key)

    write_csv(all_tests_output_path, all_rows, all_columns)
    write_csv(holm_output_path, included_rows_sorted, HOLM_COLUMNS)

    summaries = family_summaries(included_rows)
    write_markdown(
        summary_output_path,
        summary_markdown(
            all_rows=all_rows,
            included_rows=included_rows,
            ff1_rows_read=ff1_rows_read,
            ff3_rows_read=ff3_rows_read,
            summaries=summaries,
            ff2_manifest=ff2_manifest,
        ),
    )

    skipped_rows = count_skipped(all_rows)
    descriptive_only_rows = count_status(all_rows, "descriptive_only")
    performed_rows = count_status(all_rows, "performed")
    significant_uncorrected_count = sum(
        summary["significant_uncorrected"] for summary in summaries.values()
    )
    significant_holm_count = sum(summary["significant_holm"] for summary in summaries.values())
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "ff1_tests_path": str(ff1_tests_path),
        "ff3_tests_path": str(ff3_tests_path),
        "ff2_manifest_path": str(ff2_manifest_path) if ff2_manifest_path else "",
        "all_tests_output_path": str(all_tests_output_path),
        "holm_output_path": str(holm_output_path),
        "summary_output_path": str(summary_output_path),
        "total_rows_read": len(all_rows),
        "ff1_rows_read": ff1_rows_read,
        "ff3_rows_read": ff3_rows_read,
        "performed_rows": performed_rows,
        "skipped_rows": skipped_rows,
        "descriptive_only_rows": descriptive_only_rows,
        "holm_corrected_rows": len(included_rows),
        "correction_families": sorted(summaries),
        "family_summaries": summaries,
        "significant_uncorrected_count": significant_uncorrected_count,
        "significant_holm_count": significant_holm_count,
        "ff2_excluded_from_holm": True,
        "ff2_exclusion_reason": ff2_manifest.get(
            "reason_no_significance_tests",
            "FF2 is descriptive only and contains no significance tests.",
        ),
        "methods_used": ["Holm-Bonferroni correction"],
        "libraries_used": ["statsmodels.stats.multitest.multipletests"],
        "validation_warnings": [],
    }
    write_json(manifest_path, manifest)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Combine FF1/FF3 tests and apply Holm correction.")
    parser.add_argument("--ff1-tests", type=Path, required=True, help="Path to statistics_ff1_tests.csv")
    parser.add_argument("--ff3-tests", type=Path, required=True, help="Path to statistics_ff3_tests.csv")
    parser.add_argument("--ff2-manifest", type=Path, help="Optional path to statistics_ff2_manifest.json")
    parser.add_argument("--all-tests-output", type=Path, required=True, help="Path to statistics_all_tests.csv")
    parser.add_argument("--holm-output", type=Path, required=True, help="Path to statistics_holm_corrected.csv")
    parser.add_argument("--summary-output", type=Path, required=True, help="Path to statistics_overall_summary.md")
    parser.add_argument("--manifest", type=Path, required=True, help="Path to statistics_summary_manifest.json")
    args = parser.parse_args()

    try:
        manifest = run_combined_statistics(
            ff1_tests_path=args.ff1_tests,
            ff3_tests_path=args.ff3_tests,
            ff2_manifest_path=args.ff2_manifest,
            all_tests_output_path=args.all_tests_output,
            holm_output_path=args.holm_output,
            summary_output_path=args.summary_output,
            manifest_path=args.manifest,
        )
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print(f"Rows read: {manifest['total_rows_read']}")
    print(f"Holm-corrected rows: {manifest['holm_corrected_rows']}")
    print(f"Significant after Holm: {manifest['significant_holm_count']}")
    print(f"All tests output: {manifest['all_tests_output_path']}")
    print(f"Holm output: {manifest['holm_output_path']}")
    print(f"Summary output: {manifest['summary_output_path']}")
    print(f"Manifest: {args.manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
