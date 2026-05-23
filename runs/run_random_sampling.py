#!/usr/bin/env python3
"""
Random Sampling Runner for Baseline Comparison
===============================================

This script performs traditional random sampling for configuration optimization,
serving as a baseline to compare against agent-based optimization.

It samples configurations randomly (both binary and numeric parameters) and
runs benchmarks until a time limit is reached.

Usage:
    python runs/run_random_sampling.py --target nginx --time-limit 60
    python runs/run_random_sampling.py --target postgresql --time-limit 120
    python runs/run_random_sampling.py --target mysql-mariadb --time-limit 90

    # Run all targets
    python runs/run_random_sampling.py --all --time-limit 60

Arguments:
    --target: Target software (nginx, postgresql, mysql-mariadb, libvpx)
    --time-limit: Maximum runtime in minutes (finishes current run if exceeded)
    --numeric-strategy: Strategy for numeric parameters (random, boundary, values)
    --seed: Random seed for reproducibility
"""

import argparse
import json
import os
import random
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.absolute()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# =============================================================================
# Configuration
# =============================================================================

# Feature Model (XML) paths - complete parameter definitions and constraints
# No LLM/Performance Model needed - pure random sampling from configuration space
FEATURE_MODEL_PATHS = {
    "nginx": PROJECT_ROOT / "performance_models" / "out" / "nginx" / "FeatureModel.xml",
    "postgresql": PROJECT_ROOT / "performance_models" / "out" / "postgresql-evo" / "FeatureModel.xml",
    "mysql-mariadb": PROJECT_ROOT / "performance_models" / "out" / "mysql-mariadb" / "FeatureModel.xml",
    "libvpx": PROJECT_ROOT / "performance_models" / "out" / "libvpx" / "FeatureModel.xml",
}

# Target to config file mapping (for parameter injection)
CONFIG_FILE_PATTERNS = {
    "nginx": ["nginx.conf"],
    "postgresql": ["postgresql.conf"],
    "mysql-mariadb": ["my.cnf", "mariadb.cnf"],
    "libvpx": [],  # CLI tool, no config file
}


def _resolve_config_file_path(out_dir: Path, raw_path: str) -> Path:
    """Resolve archived config paths back into the current run_dir/deploy tree."""
    path = Path(raw_path)
    if path.is_absolute():
        parts = list(path.parts)
        if "deploy" in parts:
            deploy_index = parts.index("deploy")
            relative_path = Path(*parts[deploy_index + 1:])
            return out_dir / "deploy" / relative_path
        return out_dir / "deploy" / path.name
    return out_dir / "deploy" / path

# Feature Model name -> Config directive mapping
# Maps abstract feature names to actual config file directives
PARAMETER_MAPPING = {
    "nginx": {
        "multiAccept": ("multi_accept", "onoff"),      # on/off
        "sendfile": ("sendfile", "onoff"),             # on/off
        "compression": ("gzip", "onoff"),              # on/off
        "keepalive": ("keepalive_timeout", "value"),   # value with 's' suffix
        "tcpNoDelay": ("tcp_nodelay", "onoff"),        # on/off
        "tcpNoPush": ("tcp_nopush", "onoff"),          # on/off
        "processCount": ("worker_processes", "value"), # numeric
        "compressionLevel": ("gzip_comp_level", "value"),  # 1-9
    },
    "postgresql": {
        # Binary options
        "fsync": ("fsync", "onoff_pg"),
        "synchronousCommit": ("synchronous_commit", "onoff_pg"),
        "fullPageWrites": ("full_page_writes", "onoff_pg"),
        "trackActivities": ("track_activities", "onoff_pg"),
        "trackCounts": ("track_counts", "onoff_pg"),
        # One-hot: sharedBuffers (MB)
        "sharedBuffers_64": ("shared_buffers", "pg_memory_mb_64"),
        "sharedBuffers_128": ("shared_buffers", "pg_memory_mb_128"),
        "sharedBuffers_256": ("shared_buffers", "pg_memory_mb_256"),
        # One-hot: tempBuffers (MB)
        "tempBuffers_2": ("temp_buffers", "pg_memory_mb_2"),
        "tempBuffers_8": ("temp_buffers", "pg_memory_mb_8"),
        "tempBuffers_32": ("temp_buffers", "pg_memory_mb_32"),
        # One-hot: workMem (kB)
        "workMem_256": ("work_mem", "pg_memory_kb_256"),
        "workMem_1024": ("work_mem", "pg_memory_kb_1024"),
        "workMem_4096": ("work_mem", "pg_memory_kb_4096"),
    },
    "mysql-mariadb": {
        # Add mysql mappings as needed
    },
    "libvpx": {
        # Feature Model name -> (CLI argument, value_type)
        # Numeric
        "threads": ("threads", "value"),
        "arnrMaxFrames": ("arnr-maxframes", "value"),
        "arnrStrength": ("arnr-strength", "value"),
        # Binary - passes
        "twoPass": ("passes", "passes"),           # 0→1, 1→2
        # Binary - tiling (enables with value 1)
        "columnTiling": ("tile-columns", "tiling"),
        "rowTiling": ("tile-rows", "tiling"),
        # Binary - resize
        "allowResize": ("resize-allowed", "value"),
        # Binary - quality modes → --deadline (mutually exclusive)
        "bestQuality": ("deadline", "deadline_best"),
        "goodQuality": ("deadline", "deadline_good"),
        "rtQuality": ("deadline", "deadline_rt"),
        # Binary - rate control → --end-usage
        "constantBitrate": ("end-usage", "endusage"),  # 0→q, 1→cbr
        # Binary - alt-ref
        "autoAltRef": ("auto-alt-ref", "value"),
        "noAltRef": ("auto-alt-ref", "noaltref"),      # 1→0
    },
}

# Metric patterns (higher is better)
METRIC_PRIORITY = [
    "throughput",
    "transactions_per_second",
    "requests_per_second",
    "fps",
    "encoding_fps",
    "score",
    "mb_per_second",
]


# =============================================================================
# Data Structures
# =============================================================================

@dataclass
class Parameter:
    """Configuration parameter with type and value constraints."""
    name: str
    param_type: str  # 'bool' or 'number'
    importance: float
    possible_values: Optional[List[Any]] = None  # For bool or discrete numeric
    values: Optional[List[float]] = None  # Predefined numeric values
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    parent_parameter: Optional[str] = None  # For one-hot encoded params
    represents_value: Optional[Any] = None  # Value this bool represents
    excluded_options: Optional[List[str]] = None  # Mutually exclusive options
    optional: bool = True  # Whether this parameter is optional


@dataclass
class SamplingIteration:
    """Results from a single sampling iteration."""
    iteration: int
    timestamp: str
    parameters: Dict[str, Any]
    metrics: Dict[str, float]
    primary_metric: float
    duration_seconds: float
    success: bool
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "iteration": self.iteration,
            "timestamp": self.timestamp,
            "parameters": self.parameters,
            "metrics": self.metrics,
            "primary_metric": self.primary_metric,
            "duration_seconds": self.duration_seconds,
            "success": self.success,
            "error": self.error,
        }


@dataclass
class SamplingResult:
    """Complete results from a sampling run."""
    target: str
    time_limit_minutes: int
    total_iterations: int
    successful_iterations: int
    total_duration_seconds: float
    best_iteration: int
    best_primary_metric: float
    best_parameters: Dict[str, Any]
    numeric_strategy: str
    seed: Optional[int]
    iterations: List[SamplingIteration] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "target": self.target,
            "time_limit_minutes": self.time_limit_minutes,
            "total_iterations": self.total_iterations,
            "successful_iterations": self.successful_iterations,
            "total_duration_seconds": round(self.total_duration_seconds, 2),
            "best_iteration": self.best_iteration,
            "best_primary_metric": self.best_primary_metric,
            "best_parameters": self.best_parameters,
            "numeric_strategy": self.numeric_strategy,
            "seed": self.seed,
            "iterations": [it.to_dict() for it in self.iterations],
        }


# =============================================================================
# Feature Model Loading (XML) - No LLM, pure configuration space sampling
# =============================================================================

@dataclass
class FeatureModel:
    """Complete feature model with parameters and constraints."""
    binary_options: List[Parameter]
    numeric_options: List[Parameter]
    constraints: List[str]  # Boolean constraints

    def get_all_parameters(self) -> List[Parameter]:
        """Get all parameters (binary and numeric)."""
        return self.binary_options + self.numeric_options


def load_feature_model(target: str) -> Optional[FeatureModel]:
    """Load feature model from XML file."""
    model_path = FEATURE_MODEL_PATHS.get(target)
    if not model_path or not model_path.exists():
        print(f"[sampling] Feature model not found for {target}: {model_path}")
        return None

    try:
        tree = ET.parse(model_path)
        root = tree.getroot()

        binary_options = []
        numeric_options = []
        constraints = []

        # Parse binary options
        binary_elem = root.find("binaryOptions")
        if binary_elem is not None:
            for opt in binary_elem.findall("configurationOption"):
                param = _parse_xml_binary_option(opt)
                if param and param.name != "root":
                    binary_options.append(param)

        # Parse numeric options
        numeric_elem = root.find("numericOptions")
        if numeric_elem is not None:
            for opt in numeric_elem.findall("configurationOption"):
                param = _parse_xml_numeric_option(opt)
                if param:
                    numeric_options.append(param)

        # Parse constraints
        constraint_elem = root.find("booleanConstraints")
        if constraint_elem is not None:
            for c in constraint_elem.findall("constraint"):
                if c.text:
                    constraints.append(c.text.strip())

        print(f"[sampling] Loaded feature model: {len(binary_options)} binary, "
              f"{len(numeric_options)} numeric options, {len(constraints)} constraints")

        return FeatureModel(
            binary_options=binary_options,
            numeric_options=numeric_options,
            constraints=constraints,
        )

    except Exception as e:
        print(f"[sampling] Error loading feature model: {e}")
        return None


def _parse_xml_binary_option(opt: ET.Element) -> Optional[Parameter]:
    """Parse a binary option from XML."""
    name_elem = opt.find("name")
    if name_elem is None or not name_elem.text:
        return None

    name = name_elem.text.strip()

    # Get parent
    parent_elem = opt.find("parent")
    parent = parent_elem.text.strip() if parent_elem is not None and parent_elem.text else None

    # Get excluded options
    excluded = []
    excluded_elem = opt.find("excludedOptions")
    if excluded_elem is not None:
        for ex in excluded_elem.findall("options"):
            if ex.text:
                excluded.append(ex.text.strip())

    # Get output string (for one-hot encoding)
    output_elem = opt.find("outputString")
    represents_value = None
    if output_elem is not None and output_elem.text and output_elem.text.strip():
        try:
            represents_value = int(output_elem.text.strip())
        except ValueError:
            represents_value = output_elem.text.strip()

    # Check if optional
    optional_elem = opt.find("optional")
    optional = optional_elem.text.strip().lower() == "true" if optional_elem is not None and optional_elem.text else True

    return Parameter(
        name=name,
        param_type="bool",
        importance=0.0,  # Will be updated from performance model
        possible_values=[0, 1],
        parent_parameter=parent if parent and parent != "root" else None,
        represents_value=represents_value,
        excluded_options=excluded if excluded else None,
        optional=optional,
    )


def _parse_xml_numeric_option(opt: ET.Element) -> Optional[Parameter]:
    """Parse a numeric option from XML."""
    name_elem = opt.find("name")
    if name_elem is None or not name_elem.text:
        return None

    name = name_elem.text.strip()

    # Get parent
    parent_elem = opt.find("parent")
    parent = parent_elem.text.strip() if parent_elem is not None and parent_elem.text else None

    # Get min/max values
    min_elem = opt.find("minValue")
    max_elem = opt.find("maxValue")
    min_value = float(min_elem.text.strip()) if min_elem is not None and min_elem.text else None
    max_value = float(max_elem.text.strip()) if max_elem is not None and max_elem.text else None

    # Get predefined values
    values = None
    values_elem = opt.find("values")
    if values_elem is not None and values_elem.text:
        values = [float(v.strip()) for v in values_elem.text.split(";") if v.strip()]

    return Parameter(
        name=name,
        param_type="number",
        importance=0.0,
        values=values,
        min_value=min_value,
        max_value=max_value,
        parent_parameter=parent if parent and parent != "root" else None,
    )


# =============================================================================
# Random Sampling
# =============================================================================

def sample_parameters(
    parameters: List[Parameter],
    strategy: str = "random",
    feature_model: Optional[FeatureModel] = None,
) -> Dict[str, Any]:
    """
    Generate a random configuration by sampling all parameters.

    Args:
        parameters: List of parameters to sample
        strategy: Sampling strategy for numeric parameters
            - 'random': Random value within range
            - 'boundary': Only min or max values
            - 'values': Only predefined values (falls back to random if none)
        feature_model: Optional feature model with constraints

    Returns:
        Dict mapping parameter names to sampled values
    """
    sampled: Dict[str, Any] = {}

    # Group parameters by parent (for one-hot encoding / exclusive options)
    groups: Dict[str, List[Parameter]] = {}
    regular_params: List[Parameter] = []

    # Also track parameters with excluded options (mutual exclusion)
    exclusive_groups: Dict[str, Set[str]] = {}

    for param in parameters:
        # Check for explicit parent
        if param.parent_parameter and param.parent_parameter != "root":
            if param.parent_parameter not in groups:
                groups[param.parent_parameter] = []
            groups[param.parent_parameter].append(param)
        # Check for excluded_options (mutual exclusion without parent)
        elif param.excluded_options:
            # Find or create the exclusive group
            group_key = None
            for key, members in exclusive_groups.items():
                if param.name in members or any(ex in members for ex in param.excluded_options):
                    group_key = key
                    break
            if group_key is None:
                group_key = param.name
                exclusive_groups[group_key] = {param.name}
            exclusive_groups[group_key].add(param.name)
            for ex in param.excluded_options:
                exclusive_groups[group_key].add(ex)

            if group_key not in groups:
                groups[group_key] = []
            if param not in groups[group_key]:
                groups[group_key].append(param)
        else:
            regular_params.append(param)

    # Sample regular parameters (no exclusion constraints)
    for param in regular_params:
        value = _sample_single_parameter(param, strategy)
        if value is not None:
            sampled[param.name] = value

    # Sample parameter groups (one-hot / exclusive)
    for group_key, group_params in groups.items():
        if not group_params:
            continue

        # Find all params that should be in this group
        group_names = {p.name for p in group_params}
        for param in group_params:
            if param.excluded_options:
                for ex in param.excluded_options:
                    # Find the excluded param in parameters list
                    for p in parameters:
                        if p.name == ex and p not in group_params:
                            group_params.append(p)
                            group_names.add(p.name)

        # Randomly select one parameter from the group to be active
        selected_param = random.choice(group_params)

        # Set selected to 1, others to 0
        for param in group_params:
            if param.param_type == "bool":
                sampled[param.name] = 1 if param.name == selected_param.name else 0

        # If the selected param represents a value, set the parent parameter
        if selected_param.represents_value is not None:
            sampled[group_key] = selected_param.represents_value

    return sampled


def _sample_single_parameter(param: Parameter, strategy: str) -> Any:
    """Sample a single parameter based on its type and constraints."""
    if param.param_type == "bool":
        # Binary parameters: random 0 or 1
        return random.choice([0, 1])

    elif param.param_type == "number":
        # Numeric parameters: depends on strategy

        # If predefined values exist and strategy is 'values', use them
        if param.values and (strategy == "values" or strategy == "random"):
            return random.choice(param.values)

        # If no range defined, try example_values
        if param.min_value is None or param.max_value is None:
            if param.values:
                return random.choice(param.values)
            return None

        if strategy == "boundary":
            # Only min or max
            return random.choice([param.min_value, param.max_value])

        elif strategy == "random":
            # Random value within range
            # Check if values seem to be integers
            if param.min_value == int(param.min_value) and param.max_value == int(param.max_value):
                return random.randint(int(param.min_value), int(param.max_value))
            else:
                return round(random.uniform(param.min_value, param.max_value), 2)

        elif strategy == "values":
            # Predefined values only, fallback to boundary
            if param.values:
                return random.choice(param.values)
            return random.choice([param.min_value, param.max_value])

    return None


# =============================================================================
# Configuration Application
# =============================================================================

def apply_configuration(
    sampled_params: Dict[str, Any],
    target: str,
    out_dir: Path,
) -> bool:
    """Apply sampled configuration to the target software."""
    print(f"[sampling] Applying configuration with {len(sampled_params)} parameters")

    # Load existing configuration
    config_path = out_dir / "agent_configuration.json"
    if not config_path.exists():
        print(f"[sampling] Warning: No agent_configuration.json found at {config_path}")
        return False

    with open(config_path) as f:
        config = json.load(f)

    # Determine tool type (CLI vs service)
    tool_type = config.get("deployment", {}).get("tool_type", "service")

    if tool_type == "cli":
        return _apply_cli_config(config, sampled_params, config_path, target)
    else:
        return _apply_service_config(config, sampled_params, target, out_dir, config_path)


def _apply_cli_config(
    config: Dict[str, Any],
    sampled_params: Dict[str, Any],
    config_path: Path,
    target: str,
) -> bool:
    """Apply configuration for CLI tools (like libvpx, x264)."""
    param_map = PARAMETER_MAPPING.get(target, {})
    params_applied = 0

    for feature_name, new_value in sampled_params.items():
        # Skip one-hot boolean flags (e.g., sharedBuffers_64)
        if "_" in feature_name and any(c.isdigit() for c in feature_name):
            continue

        # Get mapped CLI argument name
        if feature_name in param_map:
            cli_name, value_type = param_map[feature_name]
        else:
            cli_name = feature_name
            value_type = "value"

        # Convert value based on type
        if value_type == "passes":
            # twoPass: 1 means 2-pass, 0 means 1-pass
            config_value = 2 if new_value else 1
        elif value_type == "tiling":
            # Only apply if enabled (1), value is the number of tiles
            if not new_value:
                continue  # Skip disabled tiling
            config_value = 1
        elif value_type == "deadline_best":
            if not new_value:
                continue  # Not selected
            config_value = "best"
        elif value_type == "deadline_good":
            if not new_value:
                continue
            config_value = "good"
        elif value_type == "deadline_rt":
            if not new_value:
                continue
            config_value = "realtime"
        elif value_type == "endusage":
            # constantBitrate: 0→q (constant quality), 1→cbr
            config_value = "cbr" if new_value else "q"
        elif value_type == "noaltref":
            # noAltRef=1 means auto-alt-ref=0
            if not new_value:
                continue  # Not selected
            config_value = 0
        else:
            config_value = new_value

        # Find and update the parameter in config
        for param in config.get("parameters", []):
            param_cli_name = param.get("name", "").lstrip("-")
            if param_cli_name == cli_name:
                param["value"] = config_value
                print(f"[sampling]   --{cli_name} = {config_value}")
                params_applied += 1
                break

    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)

    print(f"[sampling] Applied {params_applied} CLI parameters")
    return True


def _apply_service_config(
    config: Dict[str, Any],
    sampled_params: Dict[str, Any],
    target: str,
    out_dir: Path,
    config_path: Path,
) -> bool:
    """Apply configuration for services (nginx, postgresql, mysql)."""
    # Find the main config file
    config_files = config.get("config_files", [])
    main_config = None
    main_config_path = None

    patterns = CONFIG_FILE_PATTERNS.get(target, [])

    for cf in config_files:
        path = cf.get("path", "")
        if "docker-compose" not in path:
            basename = Path(path).name
            for pattern in patterns:
                if basename == pattern:
                    main_config = cf
                    main_config_path = _resolve_config_file_path(out_dir, path)
                    break
        if main_config and main_config_path:
            break

    if not main_config or not main_config_path:
        print(f"[sampling] Could not find main config file for {target}")
        return False

    if not main_config_path.exists():
        print(f"[sampling] Config file not found: {main_config_path}")
        return False

    # Read current content
    with open(main_config_path, "r") as f:
        content = f.read()

    # Get parameter mapping for this target
    param_map = PARAMETER_MAPPING.get(target, {})

    # Inject parameters
    params_applied = 0
    for name, new_value in sampled_params.items():
        # Get mapped directive name and type
        if name in param_map:
            directive, value_type = param_map[name]
        else:
            # Skip unmapped one-hot parameters
            if "_" in name and any(c.isdigit() for c in name):
                continue
            directive = name
            value_type = "value"

        # Convert value based on type
        if value_type == "onoff":
            # nginx on/off syntax
            config_value = "on" if new_value else "off"
        elif value_type == "onoff_pg":
            # PostgreSQL on/off syntax
            config_value = "on" if new_value else "off"
        elif value_type == "memory":
            # Memory value with MB suffix
            config_value = f"{int(new_value)}MB"
        # PostgreSQL one-hot memory parameters
        elif value_type.startswith("pg_memory_mb_"):
            if not new_value:
                continue  # Skip if not selected
            val = value_type.replace("pg_memory_mb_", "")
            config_value = f"{val}MB"
        elif value_type.startswith("pg_memory_kb_"):
            if not new_value:
                continue  # Skip if not selected
            val = value_type.replace("pg_memory_kb_", "")
            config_value = f"{val}kB"
        else:
            config_value = str(new_value)

        # Try nginx-style: directive value;
        nginx_pattern = rf"^(\s*)({re.escape(directive)}\s+)(\S+)(;.*)$"
        if re.search(nginx_pattern, content, re.MULTILINE):
            replacement = rf"\g<1>\g<2>{config_value}\g<4>"
            content = re.sub(nginx_pattern, replacement, content, flags=re.MULTILINE)
            print(f"[sampling]   {directive} = {config_value}")
            params_applied += 1
            continue

        # Try PostgreSQL/MySQL style: directive = value
        pg_pattern = rf"^(\s*)({re.escape(directive)}\s*=\s*).*$"
        if re.search(pg_pattern, content, re.MULTILINE):
            replacement = rf"\g<1>\g<2>{config_value}"
            content = re.sub(pg_pattern, replacement, content, flags=re.MULTILINE)
            print(f"[sampling]   {directive} = {config_value}")
            params_applied += 1
            continue

    # Write back
    with open(main_config_path, "w") as f:
        f.write(content)

    # Update agent_configuration.json
    main_config["content"] = content
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)

    print(f"[sampling] Applied {params_applied} parameters to config file")
    return True


def sanitize_docker_compose(out_dir: Path) -> bool:
    """
    Remove problematic sysctls and settings from docker-compose.yml.

    Some sysctls (vm.*, certain net.*) cannot be set in Docker on WSL2/Linux
    without privileged mode. This function removes them to prevent container
    startup failures during sampling.
    """
    compose_path = out_dir / "deploy" / "docker-compose.yml"

    if not compose_path.exists():
        return True  # Nothing to sanitize

    try:
        original_lines = compose_path.read_text(encoding="utf-8").splitlines(keepends=True)
        lines: List[str] = []
        removed_any = False

        problematic_sysctls = {
            "net.core.netdev_max_backlog",
            "net.ipv4.ip_local_port_range",
            "vm.dirty_background_ratio",
            "vm.dirty_ratio",
            "vm.swappiness",
            "vm.dirty_expire_centisecs",
            "vm.dirty_writeback_centisecs",
            "net.ipv4.tcp_max_syn_backlog",
            "net.ipv4.tcp_keepalive_time",
            "net.ipv4.tcp_keepalive_intvl",
            "net.ipv4.tcp_keepalive_probes",
        }

        for line in original_lines:
            stripped = line.strip()

            if re.match(r'^\s*cpuset:\s*"[^"]+"\s*$', line):
                removed_any = True
                continue

            if any(stripped.startswith(f"{key}:") for key in problematic_sysctls):
                removed_any = True
                continue

            lines.append(line)

        # Remove empty sysctls blocks after dropping unsupported keys.
        sanitized_lines: List[str] = []
        i = 0
        while i < len(lines):
            line = lines[i]
            stripped = line.strip()
            if stripped == "sysctls:":
                indent = len(line) - len(line.lstrip(" "))
                j = i + 1
                has_children = False
                while j < len(lines):
                    next_line = lines[j]
                    next_stripped = next_line.strip()
                    if not next_stripped:
                        j += 1
                        continue
                    next_indent = len(next_line) - len(next_line.lstrip(" "))
                    if next_indent <= indent:
                        break
                    has_children = True
                    break
                if not has_children:
                    removed_any = True
                    i += 1
                    continue
            sanitized_lines.append(line)
            i += 1

        sanitized_content = "".join(sanitized_lines)
        original_content = "".join(original_lines)

        if sanitized_content != original_content:
            compose_path.write_text(sanitized_content, encoding="utf-8")
            if removed_any:
                print("[sampling] Sanitized docker-compose.yml (removed problematic sysctls)")

        return True

    except Exception as e:
        print(f"[sampling] Warning: Could not sanitize docker-compose.yml: {e}")
        return True  # Don't fail on sanitization errors


def restart_service(target: str, out_dir: Path) -> bool:
    """Restart Docker service to apply new configuration."""
    deploy_dir = out_dir / "deploy"
    compose_file = "docker-compose.yml"
    compose_path = deploy_dir / compose_file

    if not compose_path.exists():
        print(f"[sampling] docker-compose.yml not found: {compose_path}")
        return False

    print(f"[sampling] Restarting {target} service...")

    # Stop existing container
    subprocess.run(
        ["docker-compose", "-f", compose_file, "down"],
        capture_output=True,
        text=True,
        cwd=str(deploy_dir),
    )

    # Start fresh to reload config files
    result = subprocess.run(
        ["docker-compose", "-f", compose_file, "up", "-d"],
        capture_output=True,
        text=True,
        cwd=str(deploy_dir),
    )

    if result.returncode != 0:
        print(f"[sampling] Restart failed: {result.stderr}")
        return False

    # Wait for service to be healthy
    print("[sampling] Waiting for service to be ready...")
    for attempt in range(30):
        result = subprocess.run(
            ["docker-compose", "-f", compose_file, "ps"],
            capture_output=True,
            text=True,
            cwd=str(deploy_dir),
        )
        output_lower = result.stdout.lower()
        if "healthy" in output_lower or "(running)" in output_lower or " up " in output_lower:
            if target == "nginx":
                try:
                    from benchmarks.benchmark_nginx import NginxBenchmark
                    benchmark = NginxBenchmark(out_dir)
                    for _ in range(15):
                        for candidate_port in benchmark.port_candidates:
                            status = benchmark._probe_http_port(candidate_port)
                            if status == "200":
                                print(f"[sampling] Service is ready (HTTP 200 on {candidate_port})")
                                return True
                        time.sleep(1)
                    print("[sampling] Service is up but nginx did not return HTTP 200 in time")
                    return False
                except Exception as e:
                    print(f"[sampling] Warning: nginx readiness probe failed: {e}")
                    return False

            print("[sampling] Service is ready")
            return True
        time.sleep(2)

    print("[sampling] Service did not become ready in time")
    return False


# =============================================================================
# Benchmarking
# =============================================================================

def run_benchmark(target: str, out_dir: Path) -> Dict[str, float]:
    """Run benchmark for the target software."""
    print(f"[sampling] Running benchmark for {target}...")

    try:
        if target == "nginx":
            from benchmarks.benchmark_nginx import NginxBenchmark
            benchmark = NginxBenchmark(out_dir)
        elif target == "postgresql":
            from benchmarks.benchmark_postgresql import PostgreSQLBenchmark
            benchmark = PostgreSQLBenchmark(out_dir)
        elif target == "mysql-mariadb":
            from benchmarks.benchmark_mysql import MySQLBenchmark
            benchmark = MySQLBenchmark(out_dir)
        elif target == "libvpx":
            from benchmarks.benchmark_libvpx import LibvpxBenchmark
            benchmark = LibvpxBenchmark(out_dir)
        else:
            print(f"[sampling] Unknown target: {target}")
            return {}

        results = benchmark.execute()

        if not results:
            print(f"[sampling] Benchmark returned no results")
            return {}

        metrics = {}
        for result in results:
            if result.success:
                for key, value in result.metrics.items():
                    if isinstance(value, (int, float)):
                        metrics[f"{result.name}_{key}"] = value

        if not metrics:
            print(f"[sampling] No successful benchmark results")

        return metrics

    except Exception as e:
        import traceback
        print(f"[sampling] Benchmark error: {e}")
        traceback.print_exc()
        return {}


def get_primary_metric(metrics: Dict[str, float]) -> float:
    """Extract primary metric from benchmark results (higher is better)."""
    for pattern in METRIC_PRIORITY:
        for key, value in metrics.items():
            if pattern in key.lower():
                return value
    if metrics:
        return list(metrics.values())[0]
    return 0.0


# =============================================================================
# Main Sampling Loop
# =============================================================================

def run_random_sampling(
    target: str,
    time_limit_minutes: int,
    run_dir: Path,
    results_dir: Path,
    numeric_strategy: str = "random",
    seed: Optional[int] = None,
) -> SamplingResult:
    """
    Run random sampling until time limit is reached.

    Args:
        target: Target software (nginx, postgresql, etc.)
        time_limit_minutes: Maximum runtime in minutes
        run_dir: Run directory containing agent_configuration.json and deploy/
        results_dir: Directory to save sampling results
        numeric_strategy: Strategy for numeric parameters
        seed: Random seed for reproducibility

    Returns:
        SamplingResult with all iterations and best configuration
    """
    print(f"\n{'='*60}")
    print(f"[sampling] RANDOM SAMPLING: {target}")
    print(f"[sampling] Time limit: {time_limit_minutes} minutes")
    print(f"[sampling] Numeric strategy: {numeric_strategy}")
    print(f"[sampling] Run directory: {run_dir}")
    print(f"[sampling] Results directory: {results_dir}")
    print(f"{'='*60}\n")

    # Sanitize docker-compose.yml to remove problematic sysctls
    # This prevents container startup failures due to invalid sysctls
    sanitize_docker_compose(run_dir)

    # Set random seed
    if seed is not None:
        random.seed(seed)
        print(f"[sampling] Using random seed: {seed}")

    # Load feature model (XML) - contains complete parameter definitions and constraints
    # No LLM involved - pure random sampling from the configuration space
    feature_model = load_feature_model(target)

    if not feature_model:
        raise FileNotFoundError(f"Feature model required for {target}")

    parameters = feature_model.get_all_parameters()
    print(f"[sampling] Loaded {len(parameters)} parameters from feature model")

    # Initialize tracking
    start_time = time.time()
    time_limit_seconds = time_limit_minutes * 60

    iterations: List[SamplingIteration] = []
    best_iteration_idx = -1
    best_primary_metric = float("-inf")
    best_parameters: Dict[str, Any] = {}

    iteration = 0

    while True:
        elapsed = time.time() - start_time
        remaining = time_limit_seconds - elapsed

        # Check if time is up (but finish current iteration)
        if remaining <= 0 and iteration > 0:
            print(f"\n[sampling] Time limit reached after {iteration} iterations")
            break

        iteration += 1
        iteration_start = time.time()

        print(f"\n[sampling] === Iteration {iteration} ===")
        print(f"[sampling] Elapsed: {elapsed/60:.1f}m, Remaining: {max(0, remaining)/60:.1f}m")

        # Sample new configuration
        sampled_params = sample_parameters(parameters, numeric_strategy, feature_model)
        print(f"[sampling] Sampled {len(sampled_params)} parameters")

        # Apply configuration (to run_dir)
        success = apply_configuration(sampled_params, target, run_dir)

        if not success:
            print(f"[sampling] Failed to apply configuration")
            iteration_result = SamplingIteration(
                iteration=iteration,
                timestamp=datetime.now().isoformat(),
                parameters=sampled_params,
                metrics={},
                primary_metric=0.0,
                duration_seconds=time.time() - iteration_start,
                success=False,
                error="Failed to apply configuration",
            )
            iterations.append(iteration_result)
            continue

        # Restart service (in run_dir/deploy)
        if target != "libvpx":  # CLI tools don't need restart
            if not restart_service(target, run_dir):
                print(f"[sampling] Failed to restart service")
                iteration_result = SamplingIteration(
                    iteration=iteration,
                    timestamp=datetime.now().isoformat(),
                    parameters=sampled_params,
                    metrics={},
                    primary_metric=0.0,
                    duration_seconds=time.time() - iteration_start,
                    success=False,
                    error="Failed to restart service",
                )
                iterations.append(iteration_result)
                continue

        # Run benchmark (uses run_dir for config)
        metrics = run_benchmark(target, run_dir)

        if not metrics:
            print(f"[sampling] Benchmark failed")
            iteration_result = SamplingIteration(
                iteration=iteration,
                timestamp=datetime.now().isoformat(),
                parameters=sampled_params,
                metrics={},
                primary_metric=0.0,
                duration_seconds=time.time() - iteration_start,
                success=False,
                error="Benchmark failed",
            )
            iterations.append(iteration_result)
            continue

        # Extract primary metric
        primary_metric = get_primary_metric(metrics)

        # Track best
        if primary_metric > best_primary_metric:
            best_primary_metric = primary_metric
            best_iteration_idx = iteration
            best_parameters = sampled_params.copy()
            print(f"[sampling] NEW BEST: {primary_metric:.2f}")

        # Create iteration result
        iteration_duration = time.time() - iteration_start
        iteration_result = SamplingIteration(
            iteration=iteration,
            timestamp=datetime.now().isoformat(),
            parameters=sampled_params,
            metrics=metrics,
            primary_metric=primary_metric,
            duration_seconds=iteration_duration,
            success=True,
        )
        iterations.append(iteration_result)

        print(f"[sampling] Primary metric: {primary_metric:.2f}")
        print(f"[sampling] Best so far: {best_primary_metric:.2f} (iteration {best_iteration_idx})")
        print(f"[sampling] Iteration duration: {iteration_duration:.1f}s")

    # Calculate totals
    total_duration = time.time() - start_time
    successful_iterations = sum(1 for it in iterations if it.success)

    # Create result
    result = SamplingResult(
        target=target,
        time_limit_minutes=time_limit_minutes,
        total_iterations=len(iterations),
        successful_iterations=successful_iterations,
        total_duration_seconds=total_duration,
        best_iteration=best_iteration_idx,
        best_primary_metric=best_primary_metric,
        best_parameters=best_parameters,
        numeric_strategy=numeric_strategy,
        seed=seed,
        iterations=iterations,
    )

    # Save final results
    _save_results(result, results_dir)

    # Print summary
    print(f"\n{'='*60}")
    print(f"[sampling] SAMPLING COMPLETE")
    print(f"[sampling] Total iterations: {len(iterations)}")
    print(f"[sampling] Successful iterations: {successful_iterations}")
    print(f"[sampling] Total duration: {total_duration/60:.1f} minutes")
    print(f"[sampling] Best iteration: {best_iteration_idx}")
    print(f"[sampling] Best primary metric: {best_primary_metric:.2f}")
    print(f"{'='*60}\n")

    return result


def _save_results(result: SamplingResult, out_dir: Path) -> None:
    """Save complete sampling results."""
    results_path = out_dir / "sampling_results.json"
    with open(results_path, "w") as f:
        json.dump(result.to_dict(), f, indent=2)
    print(f"[sampling] Results saved to {results_path}")


# =============================================================================
# Entry Point
# =============================================================================

def get_results_dir() -> Path:
    """Get base results directory."""
    return PROJECT_ROOT / "runs" / "sampling_results"


def main():
    parser = argparse.ArgumentParser(
        description="Run random sampling for baseline comparison"
    )
    parser.add_argument(
        "--target",
        type=str,
        choices=["nginx", "postgresql", "mysql-mariadb", "libvpx"],
        help="Target software to sample",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run sampling for all targets",
    )
    parser.add_argument(
        "--time-limit",
        type=int,
        required=True,
        help="Time limit in minutes (finishes current run if exceeded)",
    )
    parser.add_argument(
        "--numeric-strategy",
        type=str,
        choices=["random", "boundary", "values"],
        default="random",
        help="Strategy for numeric parameters (default: random)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--run-dir",
        type=str,
        required=True,
        help="Run directory containing agent_configuration.json and deploy/ subdirectory",
    )

    args = parser.parse_args()

    if not args.target and not args.all:
        parser.error("Either --target or --all must be specified")

    run_dir = Path(args.run_dir)
    if not run_dir.exists():
        parser.error(f"--run-dir does not exist: {run_dir}")

    # Validate structure
    if not (run_dir / "agent_configuration.json").exists():
        parser.error(f"agent_configuration.json not found in {run_dir}")
    if not (run_dir / "deploy").exists():
        parser.error(f"deploy/ subdirectory not found in {run_dir}")

    targets = ["nginx", "postgresql", "mysql-mariadb"] if args.all else [args.target]

    for target in targets:
        # Create output directory in baseline_results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_dir = PROJECT_ROOT / "runs" / "baseline_results" / target / f"sampling_{timestamp}"
        results_dir.mkdir(parents=True, exist_ok=True)

        # Run sampling
        try:
            run_random_sampling(
                target=target,
                time_limit_minutes=args.time_limit,
                run_dir=run_dir,
                results_dir=results_dir,
                numeric_strategy=args.numeric_strategy,
                seed=args.seed,
            )
        except Exception as e:
            print(f"[sampling] Error running sampling for {target}: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()
