import argparse
import json
import os
import shutil
import xml.etree.ElementTree as ET
from typing import Dict, List, Tuple
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LassoCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT_DIR = BASE_DIR / "in"
DEFAULT_OUTPUT_DIR = BASE_DIR / "out"


def is_energy_column(name: str) -> bool:
    if name is None:
        return False
    return "energy" in str(name).lower()


def parse_feature_model(xml_path: str) -> tuple[str, dict[str, dict]]:
    tree = ET.parse(xml_path)
    root = tree.getroot()

    software_name = root.get("name") or "unknown_software"
    params: dict[str, dict] = {}

    # Parse binary options
    for cfg in root.findall(".//binaryOptions/configurationOption"):
        name_el = cfg.find("name")
        if name_el is None or not name_el.text:
            continue

        name = name_el.text.strip()

        # Check if this is a parent with children (enum-like)
        children = cfg.findall("children/option")
        if children:
            # This is an enum parent
            options = [child.text.strip() for child in children if child.text]
            params[name] = {
                "type": "enum",
                "options": options
            }
        else:
            # This is a regular boolean option
            params[name] = {
                "type": "bool"
            }

    # Parse numeric options
    for cfg in root.findall(".//numericOptions/configurationOption"):
        name_el = cfg.find("name")
        if name_el is None or not name_el.text:
            continue

        name = name_el.text.strip()

        min_val_el = cfg.find("minValue")
        max_val_el = cfg.find("maxValue")
        step_el = cfg.find("stepFunction")
        values_el = cfg.find("values")

        param_info = {"type": "number"}

        # Handle minValue/maxValue/stepFunction format
        if min_val_el is not None and min_val_el.text:
            param_info["min"] = float(min_val_el.text.strip())
        if max_val_el is not None and max_val_el.text:
            param_info["max"] = float(max_val_el.text.strip())
        if step_el is not None and step_el.text:
            param_info["step"] = step_el.text.strip()

        # Handle values format (semicolon-separated values)
        if values_el is not None and values_el.text:
            values_str = values_el.text.strip()
            if values_str:
                # Parse semicolon-separated values
                value_list = [float(v.strip()) for v in values_str.split(";") if v.strip()]
                if value_list:
                    param_info["model_values"] = value_list

        params[name] = param_info

    # Also check for legacy format without binaryOptions/numericOptions wrapper
    for cfg in root.findall(".//configurationOption"):
        # Skip if already processed
        name_el = cfg.find("name")
        if name_el is None or not name_el.text:
            continue
        name = name_el.text.strip()
        if name in params:
            continue

        type_el = cfg.find("type")
        if type_el is not None and type_el.text:
            ptype = type_el.text.strip()
        else:
            ptype = "bool"

        params[name] = {"type": ptype}

    return software_name, params

def load_measurements(csv_path: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(csv_path, sep=None, engine="python")
    except Exception:
        df = pd.read_csv(csv_path, sep=";")
    return df


def infer_target_metric(
    df: pd.DataFrame,
    feature_model_params: Dict[str, dict],
    explicit_target: str | None = None,
) -> str:
    if explicit_target is not None:
        if explicit_target not in df.columns:
            raise ValueError(f"Target metric '{explicit_target}' not found in CSV columns.")
        if is_energy_column(explicit_target):
            raise ValueError(f"Target metric '{explicit_target}' is an energy column, which is not allowed.")
        return explicit_target

    feature_names = set(feature_model_params.keys())

    numeric_cols = list(df.select_dtypes(include=["number"]).columns)
    numeric_cols = [c for c in numeric_cols if not is_energy_column(c)]

    if "performance" in df.columns and "performance" in numeric_cols:
        return "performance"

    candidates = [c for c in numeric_cols if c not in feature_names]
    if not candidates:
        raise ValueError("Could not infer a numeric non-energy target metric column.")
    return candidates[-1]


def detect_onehot_encoded_params(df: pd.DataFrame, param_name: str) -> tuple[bool, list[str], list]:
    """
    Detect if a parameter is one-hot encoded in the DataFrame.
    Returns (is_onehot, column_names, values) where:
    - is_onehot: True if one-hot encoding detected
    - column_names: list of column names like ['level_1', 'level_2', ...]
    - values: list of the numeric values [1, 2, ...]
    """
    # Look for columns matching {param_name}_{value} pattern
    prefix = f"{param_name}_"
    potential_cols = [c for c in df.columns if c.startswith(prefix)]

    if len(potential_cols) < 2:
        return False, [], []

    # Try to extract numeric values from column names
    values = []
    for col in potential_cols:
        suffix = col[len(prefix):]
        try:
            # Try to parse as int or float
            if '.' in suffix:
                values.append(float(suffix))
            else:
                values.append(int(suffix))
        except ValueError:
            # Not a numeric suffix, not one-hot encoding
            return False, [], []

    # Check that these columns contain only 0/1 values
    for col in potential_cols:
        unique_vals = df[col].dropna().unique()
        if not all(v in [0, 1, 0.0, 1.0] for v in unique_vals):
            return False, [], []

    # Sort by value
    sorted_pairs = sorted(zip(values, potential_cols))
    sorted_values = [v for v, _ in sorted_pairs]
    sorted_cols = [c for _, c in sorted_pairs]

    return True, sorted_cols, sorted_values


def preprocess_features(
    df: pd.DataFrame,
    feature_model_params: Dict[str, dict],
    target_metric: str,
) -> Tuple[pd.DataFrame, pd.Series, Dict[str, List[str]], Dict[str, List[str]], Dict[str, dict]]:
    dropped_not_in_model: List[str] = []
    dropped_constant: List[str] = []
    dropped_missing: List[str] = []
    dropped_invalid_encoding: List[str] = []

    feature_to_columns: Dict[str, List[str]] = {}
    feature_value_info: Dict[str, dict] = {}
    processed = pd.DataFrame(index=df.index)

    # Track parameters that have one-hot encoded columns
    onehot_parents = set()

    # First pass: detect one-hot encoded parameters
    # Check all parameters in feature model, even if they're not in the CSV
    # (because one-hot columns might be in CSV instead of parent)
    for name, param_info in feature_model_params.items():
        if name == target_metric:
            continue

        # Always check for one-hot encoding, even if parent column is missing
        is_onehot, onehot_cols, onehot_values = detect_onehot_encoded_params(df, name)
        if is_onehot:
            onehot_parents.add(name)
            # Process each one-hot column as a separate boolean parameter
            for col, val in zip(onehot_cols, onehot_values):
                processed[col] = df[col].astype(float)
                feature_to_columns[col] = [col]
                # Store value info for each one-hot column
                info_dict = {
                    "type": "bool",
                    "possible_values": [0, 1],
                    "represents_value": val,
                    "parent_parameter": name
                }
                feature_value_info[col] = info_dict

    # Second pass: process regular parameters
    for name, param_info in feature_model_params.items():
        if name == target_metric:
            continue
        if name in onehot_parents:
            # Skip parent - already processed as individual columns
            dropped_constant.append(name)
            continue
        if name not in df.columns:
            dropped_missing.append(name)
            continue

        series = df[name]

        if series.nunique(dropna=False) <= 1:
            dropped_constant.append(name)
            continue

        ptype_lower = str(param_info.get("type", "bool")).lower()

        # Collect value information from actual data
        value_info = {"type": ptype_lower}

        if ptype_lower in {"bool", "boolean"}:
            s = series.astype(str).str.strip().str.lower()
            mapping = {
                "true": 1,
                "1": 1,
                "yes": 1,
                "y": 1,
                "false": 0,
                "0": 0,
                "no": 0,
                "n": 0,
            }
            encoded = s.map(mapping)

            if encoded.isna().all():
                dropped_invalid_encoding.append(name)
                continue

            processed[name] = encoded.astype(float)
            feature_to_columns[name] = [name]
            value_info["possible_values"] = [0, 1]

        elif ptype_lower in {"int", "integer", "float", "double", "number"}:
            encoded = pd.to_numeric(series, errors="coerce")

            if encoded.isna().all():
                dropped_invalid_encoding.append(name)
                continue

            processed[name] = encoded
            feature_to_columns[name] = [name]

            # Extract numeric range from data
            value_info["observed_min"] = float(encoded.min())
            value_info["observed_max"] = float(encoded.max())
            # Get unique values as examples (limit to 10)
            unique_vals = sorted(encoded.dropna().unique())[:10]
            value_info["example_values"] = [float(v) for v in unique_vals]

            # Include model-specified range if available
            if "min" in param_info:
                value_info["model_min"] = param_info["min"]
            if "max" in param_info:
                value_info["model_max"] = param_info["max"]
            if "step" in param_info:
                value_info["step_function"] = param_info["step"]
            if "model_values" in param_info:
                value_info["model_values"] = param_info["model_values"]

        elif ptype_lower in {"enum", "string"}:
            # Get unique values from data
            unique_vals = series.dropna().unique()
            value_info["observed_values"] = sorted([str(v) for v in unique_vals])

            # Include model-specified options if available
            if "options" in param_info:
                value_info["model_options"] = param_info["options"]

            dummies = pd.get_dummies(series.astype(str), prefix=name)

            if dummies.shape[1] <= 1:
                dropped_constant.append(name)
                continue

            if dummies.isna().all().all():
                dropped_invalid_encoding.append(name)
                continue

            processed = pd.concat([processed, dummies], axis=1)
            feature_to_columns[name] = list(dummies.columns)

        else:
            # Default handling for unknown types
            unique_vals = series.dropna().unique()
            value_info["observed_values"] = sorted([str(v) for v in unique_vals])

            dummies = pd.get_dummies(series.astype(str), prefix=name)

            if dummies.shape[1] <= 1:
                dropped_constant.append(name)
                continue

            if dummies.isna().all().all():
                dropped_invalid_encoding.append(name)
                continue

            processed = pd.concat([processed, dummies], axis=1)
            feature_to_columns[name] = list(dummies.columns)

        # Don't overwrite one-hot column metadata
        if name not in feature_value_info:
            feature_value_info[name] = value_info

    # Collect all one-hot encoded column names to exclude from "not in model"
    onehot_cols_used = set()
    for cols in feature_to_columns.values():
        if len(cols) > 1:  # If multiple columns map to one parameter, likely one-hot
            onehot_cols_used.update(cols)

    csv_only = [
        c
        for c in df.columns
        if c not in feature_model_params
        and c != target_metric
        and not is_energy_column(c)
        and c not in onehot_cols_used  # Exclude one-hot encoded columns
    ]
    dropped_not_in_model.extend(csv_only)

    data = pd.concat([processed, df[[target_metric]]], axis=1)

    data = data.dropna(subset=[target_metric])

    X = data.drop(columns=[target_metric])
    y = data[target_metric]

    X = X.dropna(axis=1, how="all")

    if X.shape[1] == 0:
        raise ValueError("All features are empty after removing invalid/NaN-only columns.")

    X = X.astype(float)
    X = X.fillna(X.median())

    dropped_info = {
        "not_in_feature_model": sorted(set(dropped_not_in_model)),
        "constant": sorted(set(dropped_constant)),
        "missing_in_csv": sorted(set(dropped_missing)),
        "invalid_encoding": sorted(set(dropped_invalid_encoding)),
        "ignored_energy_columns": sorted(
            {c for c in df.columns if is_energy_column(c)}
        ),
    }

    return X, y, feature_to_columns, dropped_info, feature_value_info



def aggregate_importances_per_parameter(
    per_column_values: Dict[str, float],
    feature_to_columns: Dict[str, List[str]],
) -> Dict[str, float]:
    """
    Map column importances to parameter names.
    Since we now treat one-hot columns as individual parameters,
    this simply returns the per-column values as-is.
    """
    # Just return the column values - no aggregation needed
    # Each column is now its own parameter (including one-hot columns)
    return dict(per_column_values)


def run_models(
    X: pd.DataFrame,
    y: pd.Series,
    feature_to_columns: Dict[str, List[str]],
    critical_threshold: float = 0.5,
):
    column_names = list(X.columns)

    print()
    print("Step 1/2: Training RandomForestRegressor...")
    rf = RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X, y)
    print("RandomForestRegressor finished.")

    rf_imp_raw = rf.feature_importances_
    rf_per_column = {
        col: float(imp) for col, imp in zip(column_names, rf_imp_raw)
    }
    rf_per_param = aggregate_importances_per_parameter(rf_per_column, feature_to_columns)

    rf_max = max(rf_per_param.values()) if rf_per_param else 1.0
    if rf_max == 0:
        rf_max = 1.0
    rf_per_param_norm = {k: v / rf_max for k, v in rf_per_param.items()}

    print()
    print("Step 2/2: Training LassoCV (this can take some time)...")
    model = make_pipeline(
        StandardScaler(with_mean=True, with_std=True),
        LassoCV(cv=5, random_state=42, n_jobs=-1, verbose=True),
    )
    model.fit(X, y)
    print("LassoCV finished.")

    lasso_coef = model.named_steps["lassocv"].coef_
    lasso_per_column = {
        col: float(coef) for col, coef in zip(column_names, lasso_coef)
    }
    lasso_abs_per_column = {c: abs(v) for c, v in lasso_per_column.items()}
    lasso_per_param = aggregate_importances_per_parameter(
        lasso_abs_per_column,
        feature_to_columns,
    )

    if lasso_per_param:
        lasso_max = max(lasso_per_param.values())
    else:
        lasso_max = 1.0
    if lasso_max == 0:
        lasso_max = 1.0
    lasso_per_param_norm = {k: v / lasso_max for k, v in lasso_per_param.items()}

    combined_importance: Dict[str, float] = {}
    for param in set(rf_per_param_norm.keys()) | set(lasso_per_param_norm.keys()):
        rfi = rf_per_param_norm.get(param, 0.0)
        lsi = lasso_per_param_norm.get(param, 0.0)
        combined_importance[param] = float((rfi + lsi) / 2.0)

    critical = {p for p, imp in combined_importance.items() if imp >= critical_threshold}
    recommended = {p for p, imp in combined_importance.items() if 0.0 < imp < critical_threshold}

    return {
        "rf_per_param": rf_per_param_norm,
        "lasso_per_param": lasso_per_param_norm,
        "combined_importance": combined_importance,
        "critical": critical,
        "recommended": recommended,
    }

def build_result_json(
    target_metric: str,
    feature_model_params: Dict[str, dict],
    model_result: Dict,
    dropped_info: Dict[str, List[str]],
    feature_value_info: Dict[str, dict],
) -> Dict:
    critical_entries = []
    for name in sorted(
        model_result["critical"],
        key=lambda n: model_result["combined_importance"].get(n, 0.0),
        reverse=True,
    ):
        # Get type from feature_value_info first (for one-hot columns), then feature_model_params
        param_type = None
        if name in feature_value_info:
            param_type = feature_value_info[name].get("type")
        if param_type is None:
            param_type = feature_model_params.get(name, {}).get("type")

        entry = {
            "name": name,
            "importance": model_result["combined_importance"].get(name, 0.0),
            "type": param_type,
            "sources": [
                s
                for s, selected in {
                    "random_forest": model_result["rf_per_param"].get(name, 0.0) > 0.0,
                    "lasso": model_result["lasso_per_param"].get(name, 0.0) > 0.0,
                }.items()
                if selected
            ],
        }

        # Add value information if available
        if name in feature_value_info:
            value_info = feature_value_info[name]
            if "possible_values" in value_info:
                entry["possible_values"] = value_info["possible_values"]
            if "observed_values" in value_info:
                entry["observed_values"] = value_info["observed_values"]
            if "model_options" in value_info:
                entry["options"] = value_info["model_options"]
            if "example_values" in value_info:
                entry["example_values"] = value_info["example_values"]
            if "observed_min" in value_info:
                entry["observed_min"] = value_info["observed_min"]
            if "observed_max" in value_info:
                entry["observed_max"] = value_info["observed_max"]
            if "model_min" in value_info:
                entry["min"] = value_info["model_min"]
            if "model_max" in value_info:
                entry["max"] = value_info["model_max"]
            if "step_function" in value_info:
                entry["step_function"] = value_info["step_function"]
            if "model_values" in value_info:
                entry["values"] = value_info["model_values"]
            if "represents_value" in value_info:
                entry["represents_value"] = value_info["represents_value"]
            if "parent_parameter" in value_info:
                entry["parent_parameter"] = value_info["parent_parameter"]

        critical_entries.append(entry)

    recommended_only = model_result["recommended"] - model_result["critical"]
    recommended_entries = []
    for name in sorted(
        recommended_only,
        key=lambda n: model_result["combined_importance"].get(n, 0.0),
        reverse=True,
    ):
        # Get type from feature_value_info first (for one-hot columns), then feature_model_params
        param_type = None
        if name in feature_value_info:
            param_type = feature_value_info[name].get("type")
        if param_type is None:
            param_type = feature_model_params.get(name, {}).get("type")

        entry = {
            "name": name,
            "importance": model_result["combined_importance"].get(name, 0.0),
            "type": param_type,
            "sources": [
                s
                for s, selected in {
                    "random_forest": model_result["rf_per_param"].get(name, 0.0) > 0.0,
                    "lasso": model_result["lasso_per_param"].get(name, 0.0) > 0.0,
                }.items()
                if selected
            ],
        }

        # Add value information if available
        if name in feature_value_info:
            value_info = feature_value_info[name]
            if "possible_values" in value_info:
                entry["possible_values"] = value_info["possible_values"]
            if "observed_values" in value_info:
                entry["observed_values"] = value_info["observed_values"]
            if "model_options" in value_info:
                entry["options"] = value_info["model_options"]
            if "example_values" in value_info:
                entry["example_values"] = value_info["example_values"]
            if "observed_min" in value_info:
                entry["observed_min"] = value_info["observed_min"]
            if "observed_max" in value_info:
                entry["observed_max"] = value_info["observed_max"]
            if "model_min" in value_info:
                entry["min"] = value_info["model_min"]
            if "model_max" in value_info:
                entry["max"] = value_info["model_max"]
            if "step_function" in value_info:
                entry["step_function"] = value_info["step_function"]
            if "model_values" in value_info:
                entry["values"] = value_info["model_values"]
            if "represents_value" in value_info:
                entry["represents_value"] = value_info["represents_value"]
            if "parent_parameter" in value_info:
                entry["parent_parameter"] = value_info["parent_parameter"]

        recommended_entries.append(entry)

    result = {
        "target_metric": target_metric,
        "critical_parameters": critical_entries,
        "recommended_parameters": recommended_entries,
        "dropped_features": dropped_info,
    }
    return result

def discover_input_files(input_dir: str) -> Tuple[str, str]:
    if not os.path.isdir(input_dir):
        raise ValueError(f"Input directory '{input_dir}' does not exist.")

    entries = [
        f for f in os.listdir(input_dir)
        if os.path.isfile(os.path.join(input_dir, f))
    ]

    csv_files = [f for f in entries if f.lower().endswith(".csv")]
    xml_files = [f for f in entries if f.lower().endswith(".xml")]

    if len(csv_files) != 1 or len(xml_files) != 1:
        raise ValueError(
            f"Expected exactly one CSV and one XML file in '{input_dir}', "
            f"found {len(csv_files)} CSV and {len(xml_files)} XML."
        )

    csv_path = os.path.join(input_dir, csv_files[0])
    xml_path = os.path.join(input_dir, xml_files[0])
    return csv_path, xml_path


def main():
    parser = argparse.ArgumentParser(
        description="Automatic analysis of performance-relevant configuration parameters."
    )
    parser.add_argument(
        "--csv",
        default=None,
        help="Path to measurements CSV file (optional, otherwise discovered in input directory).",
    )
    parser.add_argument(
        "--xml",
        default=None,
        help="Path to FeatureModel XML file (optional, otherwise discovered in input directory).",
    )
    parser.add_argument(
        "--input-dir",
        default=str(DEFAULT_INPUT_DIR),
        help="Directory to search for input CSV and XML if not explicitly given.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Base output directory.",
    )
    parser.add_argument(
        "--target-metric",
        default=None,
        help="Name of target metric column in CSV (must not be an energy metric).",
    )
    parser.add_argument(
        "--output-name",
        default="PerformanceModel.json",
        help="Base name of output JSON file (software name is prefixed).",
    )
    args = parser.parse_args()

    if args.csv is None or args.xml is None:
        print(f"Discovering input files in '{args.input_dir}'...")
        csv_path, xml_path = discover_input_files(args.input_dir)
    else:
        csv_path = args.csv
        xml_path = args.xml

    print(f"Using CSV file: {csv_path}")
    print(f"Using XML file: {xml_path}")

    print("Parsing feature model...")
    software_name, feature_model_params = parse_feature_model(xml_path)
    if not feature_model_params:
        raise ValueError("No parameters with name attribute found in feature model XML.")
    print(f"Software name from feature model: {software_name}")
    print(f"Parsed {len(feature_model_params)} parameters from feature model.")

    print("Loading measurements CSV...")
    df = load_measurements(csv_path)
    print(f"Loaded measurements with shape: {df.shape[0]} rows, {df.shape[1]} columns.")

    target_metric = infer_target_metric(df, feature_model_params, args.target_metric)
    print(f"Using target metric: {target_metric}")

    X, y, feature_to_columns, dropped_info, feature_value_info = preprocess_features(
        df,
        feature_model_params,
        target_metric,
    )
    if X.shape[1] == 0:
        raise ValueError("No usable features after preprocessing.")

    print(f"Final feature matrix shape: {X.shape[0]} rows, {X.shape[1]} columns.")
    if dropped_info["ignored_energy_columns"]:
        print("Ignored energy-related columns:")
        for c in dropped_info["ignored_energy_columns"]:
            print(f"  - {c}")

    if dropped_info["not_in_feature_model"]:
        print("Columns present in CSV but not in feature model (ignored as features):")
        for c in dropped_info["not_in_feature_model"]:
            print(f"  - {c}")

    if dropped_info["constant"]:
        print("Features dropped because they were constant:")
        for c in dropped_info["constant"]:
            print(f"  - {c}")

    if dropped_info["missing_in_csv"]:
        print("Parameters from feature model missing in CSV:")
        for c in dropped_info["missing_in_csv"]:
            print(f"  - {c}")

    print("Running models (RandomForestRegressor and LassoCV)...")
    print("Samples before model training:")
    print("  X rows:", X.shape[0])
    print("  X cols:", X.shape[1])
    print("  y rows:", y.shape[0])

    print("\nNaN summary in X:")
    print(X.isna().sum())

    print("\nNaN summary in y:")
    print(y.isna().sum())

    model_result = run_models(X, y, feature_to_columns)

    result_json = build_result_json(
        target_metric=target_metric,
        feature_model_params=feature_model_params,
        model_result=model_result,
        dropped_info=dropped_info,
        feature_value_info=feature_value_info,
    )

    print()
    print("Critical parameters (present in both models):")
    if result_json["critical_parameters"]:
        for entry in result_json["critical_parameters"]:
            print(
                f"  - {entry['name']} "
                f"(type={entry['type']}, importance={entry['importance']:.4f}, "
                f"sources={','.join(entry.get('sources', []))})"
            )
    else:
        print("  None")

    print()
    print("Recommended parameters (present in at least one model):")
    if result_json["recommended_parameters"]:
        for entry in result_json["recommended_parameters"]:
            print(
                f"  - {entry['name']} "
                f"(type={entry['type']}, importance={entry['importance']:.4f}, "
                f"sources={','.join(entry.get('sources', []))})"
            )
    else:
        print("  None")

    output_base_dir = args.output_dir
    software_output_dir = os.path.join(output_base_dir, software_name)
    os.makedirs(software_output_dir, exist_ok=True)

    output_filename = args.output_name
    output_path = os.path.join(software_output_dir, output_filename)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result_json, f, indent=2)

    print()
    print(f"Result written to: {output_path}")

    csv_dir = os.path.dirname(os.path.abspath(csv_path))
    xml_dir = os.path.dirname(os.path.abspath(xml_path))
    input_dir_abs = os.path.abspath(args.input_dir)
    should_move = csv_dir == input_dir_abs and xml_dir == input_dir_abs

    if should_move:
        csv_target = os.path.join(software_output_dir, os.path.basename(csv_path))
        xml_target = os.path.join(software_output_dir, os.path.basename(xml_path))

        print(f"Moving input files from '{args.input_dir}' to '{software_output_dir}'...")
        shutil.move(csv_path, csv_target)
        shutil.move(xml_path, xml_target)
        print("Input files moved.")
    else:
        print("Input files not moved because they are not located in the configured input directory.")



if __name__ == "__main__":
    main()