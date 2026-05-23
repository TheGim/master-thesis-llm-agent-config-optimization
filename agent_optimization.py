#!/usr/bin/env python3
"""
Optimization Agent
==================

This agent optimizes configuration parameters based on benchmark results.
It runs after the initial configuration and execution are complete.

Architecture:
1. Load existing configuration and benchmark results
2. Use LLM to suggest parameter improvements
3. Inject parameters into config files
4. Restart service and run benchmarks
5. Repeat until convergence
"""

import argparse
import json
import os
import re
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from ma_openai.wrapper import run_agent
except Exception:
    from wrapper import run_agent  # type: ignore


# Environment configuration
OUT_DIR = os.environ.get("MA_OUT_DIR", "out")
LOG_DIR = os.environ.get("MA_LOG_DIR", os.path.join(OUT_DIR, "logs"))


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------

@dataclass
class OptimizationIteration:
    """Single optimization iteration with parameters and results."""
    iteration: int
    timestamp: str
    parameters: Dict[str, Any]
    metrics: Dict[str, float]
    primary_metric: float
    improvement_percent: float
    best_so_far: bool
    system_load: Optional[Dict[str, Any]] = None
    # Execution tracking for Forschungsfrage 1
    execution_success: bool = True
    execution_attempts: int = 1  # Total attempts (including retries)
    benchmark_success: bool = True
    recovery_attempts: int = 0  # How many recovery cycles were needed
    config_versions: int = 1  # How many config versions were tried
    errors: Optional[List[Dict[str, Any]]] = None  # List of errors encountered

    def to_dict(self) -> Dict[str, Any]:
        result = {
            "iteration": self.iteration,
            "timestamp": self.timestamp,
            "parameters": self.parameters,
            "metrics": self.metrics,
            "primary_metric": self.primary_metric,
            "improvement_percent": self.improvement_percent,
            "best_so_far": self.best_so_far,
            # Execution tracking
            "execution": {
                "success": self.execution_success,
                "attempts": self.execution_attempts,
                "benchmark_success": self.benchmark_success,
                "recovery_attempts": self.recovery_attempts,
                "config_versions": self.config_versions,
                "errors": self.errors or [],
            },
        }
        if self.system_load:
            result["system_load"] = self.system_load
        return result


# Priority patterns for identifying primary metric (higher is better)
METRIC_PRIORITY = [
    "throughput",
    "transactions_per_second",
    "requests_per_second",
    "fps",
    "encoding_fps",
    "score",
    "mb_per_second",
]


# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------

def _load_config(out_dir: Path) -> Dict[str, Any]:
    """Load agent_configuration.json."""
    config_path = out_dir / "agent_configuration.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration not found: {config_path}")
    with open(config_path) as f:
        return json.load(f)


def _load_retrieval_parameters(out_dir: Path) -> Dict[str, Any]:
    """Load agent_retrieval_parameters.json with parameter guidance."""
    retrieval_path = out_dir / "agent_retrieval_parameters.json"
    if not retrieval_path.exists():
        print(f"[optimization] Warning: Retrieval parameters not found: {retrieval_path}", flush=True)
        return {}
    with open(retrieval_path) as f:
        return json.load(f)


def _load_audit(out_dir: Path) -> Dict[str, Any]:
    """Load agent_discovery_audit.json with system context."""
    audit_path = out_dir / "agent_discovery_audit.json"
    if not audit_path.exists():
        print(f"[optimization] Warning: Audit not found: {audit_path}", flush=True)
        return {}
    with open(audit_path) as f:
        return json.load(f)


def _load_initial_benchmark(out_dir: Path) -> Optional[Dict[str, float]]:
    """Load benchmark_initial.json if it exists."""
    initial_path = out_dir / "benchmark_initial.json"
    if not initial_path.exists():
        print(f"[optimization] Warning: Initial benchmark not found: {initial_path}", flush=True)
        return None
    with open(initial_path) as f:
        data = json.load(f)
        return data.get("metrics", data)


# ---------------------------------------------------------------------------
# Config File Management
# ---------------------------------------------------------------------------

def _get_config_file_path(config: Dict[str, Any], out_dir: Path) -> Optional[Path]:
    """Get path to main config file for backup/rollback."""
    config_files = config.get("config_files", [])
    for cf in config_files:
        path = cf.get("path", "")
        if "docker-compose" not in path and (
            "postgresql.conf" in path or
            "httpd.conf" in path or
            "nginx.conf" in path or
            "mariadb.cnf" in path or
            "my.cnf" in path
        ):
            return out_dir / "deploy" / Path(path).name
    return None


def _backup_config(config: Dict[str, Any], out_dir: Path) -> Optional[str]:
    """Backup current config file before making changes."""
    config_path = _get_config_file_path(config, out_dir)
    if not config_path or not config_path.exists():
        return None
    with open(config_path, "r") as f:
        backup = f.read()
    print(f"[optimization] Config backed up", flush=True)
    return backup


def _rollback_config(config: Dict[str, Any], out_dir: Path, backup: str) -> bool:
    """Rollback to previous config backup."""
    if not backup:
        print(f"[optimization] No backup available for rollback", flush=True)
        return False
    config_path = _get_config_file_path(config, out_dir)
    if not config_path:
        return False
    with open(config_path, "w") as f:
        f.write(backup)
    print(f"[optimization] Config rolled back to previous state", flush=True)
    return True


# ---------------------------------------------------------------------------
# LLM Integration
# ---------------------------------------------------------------------------

def _debug_error_with_llm(
    target: str,
    error_msg: str,
    context: str,
    current_params: Dict[str, Any],
    model: Optional[str],
    temperature: float = 1.0,
) -> Dict[str, Any]:
    """Ask LLM to suggest alternative parameters after an error."""
    print(f"[optimization] Asking LLM to debug error...", flush=True)

    system_prompt = f"""You are a debugging expert for {target} configuration.
An error occurred during optimization. Analyze the error and suggest SAFE parameter values that will work.

IMPORTANT:
- Suggest CONSERVATIVE values that are unlikely to cause errors
- Avoid extreme values that might crash the service
- Consider the error message carefully
- Return ONLY valid JSON with parameter changes"""

    user_prompt = f"""## Error that occurred:
{error_msg}

## Context:
{context}

## Current parameters:
{json.dumps(current_params, indent=2)}

Analyze the error and suggest safer parameter values. Return JSON only:"""

    response = run_agent(
        agent_name="optimizer_debug",
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        model=model,
        temperature=temperature,
        max_tool_loops=0,
        log_to_file=True,
    )

    text = response.get("text", "")
    try:
        json_match = re.search(r'\{[^{}]*\}', text, re.DOTALL)
        if json_match:
            return json.loads(json_match.group())
    except json.JSONDecodeError:
        pass
    return {}


def _get_system_context(audit: Dict[str, Any]) -> str:
    """Extract relevant system context from audit for LLM."""
    if not audit:
        return ""

    context_parts = []

    resources = audit.get("resources", {})
    cpu_info = resources.get("cpu", {})
    mem_info = resources.get("memory", {})

    if cpu_info:
        logical_cpus = cpu_info.get("logical_cpus")
        cores = cpu_info.get("cores_per_socket")
        model = cpu_info.get("model_name", "")
        if logical_cpus:
            context_parts.append(f"CPU: {logical_cpus} threads ({cores} cores)" if cores else f"CPU: {logical_cpus} threads")
        if model:
            context_parts.append(f"Model: {model}")

    if mem_info:
        total_mb = mem_info.get("total_mb")
        if total_mb:
            context_parts.append(f"RAM: {total_mb // 1024}GB")

    os_info = audit.get("os", {})
    if os_info:
        name = os_info.get("name", "")
        if name:
            context_parts.append(f"OS: {name}")

    return ", ".join(context_parts) if context_parts else ""


def _capture_system_load() -> Dict[str, Any]:
    """Capture current system load without LLM - direct system calls."""
    load: Dict[str, Any] = {"timestamp": datetime.now(timezone.utc).isoformat()}

    # Load average from /proc/loadavg
    try:
        with open("/proc/loadavg") as f:
            parts = f.read().split()
            load["load_average"] = {
                "1min": float(parts[0]),
                "5min": float(parts[1]),
                "15min": float(parts[2])
            }
    except Exception:
        load["load_average"] = None

    # Memory from free command
    try:
        result = subprocess.run(["free", "-b"], capture_output=True, text=True, timeout=5)
        lines = result.stdout.strip().split("\n")
        mem_parts = lines[1].split()
        total = int(mem_parts[1])
        used = int(mem_parts[2])
        available = int(mem_parts[6]) if len(mem_parts) > 6 else total - used
        load["memory"] = {
            "total_bytes": total,
            "used_bytes": used,
            "available_bytes": available,
            "used_percent": round(used / total * 100, 1) if total > 0 else 0
        }
    except Exception:
        load["memory"] = None

    # CPU utilization from /proc/stat (cumulative since boot)
    try:
        with open("/proc/stat") as f:
            cpu_line = f.readline().split()
            user, nice, system, idle, iowait = map(int, cpu_line[1:6])
            total_cpu = user + nice + system + idle + iowait
            load["cpu"] = {
                "user_percent": round(user / total_cpu * 100, 1),
                "system_percent": round(system / total_cpu * 100, 1),
                "idle_percent": round(idle / total_cpu * 100, 1),
                "iowait_percent": round(iowait / total_cpu * 100, 1)
            }
    except Exception:
        load["cpu"] = None

    return load


def _get_current_parameters(config: Dict[str, Any]) -> Dict[str, Any]:
    """Get current parameter values from configuration."""
    params = {}
    for param in config.get("parameters", []):
        if not _is_runtime_optimizable_parameter(param, config.get("meta", {}).get("target", "")):
            continue
        name = param.get("name")
        value = param.get("value")
        if name:
            params[name] = value
    return params


def _is_runtime_optimizable_parameter(param: Dict[str, Any], target: str) -> bool:
    """Return True for parameters that can be re-injected without changing the benchmark object."""
    name = str(param.get("name", ""))
    location = str(param.get("location", "")).lower()
    format_str = str(param.get("format", "")).strip().lower()

    if not name:
        return False

    if target != "nginx":
        return True

    # Never optimize parameters encoded through nginx listen directives.
    # Rewriting "listen ..." mutates the benchmark endpoint itself (port, backlog, http2, reuseport).
    if format_str.startswith("listen ") or "\nlisten " in format_str:
        return False

    if "docker-compose" in location or "fstab" in location:
        return False

    if name in {"port", "ports", "listen_addresses", "network.ports", "memory.limits"}:
        return False

    if name.startswith("sysctls.") or name.startswith("storage."):
        return False

    if target == "nginx" and name in {
        "listen_ports",
        "listen_backlog",
        "listen_reuseport",
        "listen.reuseport",
        "network.backlog",
        "http2",
        "memory.cache_mb",
        "nginx.listen.reuseport",
        "nginx.http.listen.backlog",
        "nginx.http.http2",
        "tls",
        "ecdsaCertificate",
    }:
        return False

    return True


NGINX_OPTIMIZATION_DIRECTIVE_MAP = {
    "cpu.workers": "worker_processes",
    "cpu.affinity": "worker_cpu_affinity",
    "worker_processes": "worker_processes",
    "worker_cpu_affinity": "worker_cpu_affinity",
    "processCount": "worker_processes",
    "worker_connections": "worker_connections",
    "worker_rlimit_nofile": "worker_rlimit_nofile",
    "events.use": "use",
    "use": "use",
    "events.accept_mutex": "accept_mutex",
    "accept_mutex": "accept_mutex",
    "events.multi_accept": "multi_accept",
    "multi_accept": "multi_accept",
    "multiAccept": "multi_accept",
    "network.keepalive": "keepalive_timeout",
    "keepalive_timeout": "keepalive_timeout",
    "sendfile": "sendfile",
    "aio": "aio",
    "aio_write": "aio_write",
    "directio": "directio",
    "tcp_nopush": "tcp_nopush",
    "tcpNoPush": "tcp_nopush",
    "tcp_nodelay": "tcp_nodelay",
    "tcpNoDelay": "tcp_nodelay",
    "server_names_hash_bucket_size": "server_names_hash_bucket_size",
    "types_hash_max_size": "types_hash_max_size",
    "ssl_session_cache": "ssl_session_cache",
    "ssl_session_timeout": "ssl_session_timeout",
    "ssl_session_tickets": "ssl_session_tickets",
    "ssl_buffer_size": "ssl_buffer_size",
    "ssl_protocols": "ssl_protocols",
    "ssl_ciphers": "ssl_ciphers",
    "aesTls": "ssl_ciphers",
    "keepalive_requests": "keepalive_requests",
    "keepalive": "keepalive",
    "worker_shutdown_timeout": "worker_shutdown_timeout",
    "worker_priority": "worker_priority",
    "open_file_cache": "open_file_cache",
    "open_file_cache_valid": "open_file_cache_valid",
    "open_file_cache_min_uses": "open_file_cache_min_uses",
    "open_file_cache_errors": "open_file_cache_errors",
    "gzip": "gzip",
    "gzip_comp_level": "gzip_comp_level",
    "gzip_min_length": "gzip_min_length",
    "gzip_types": "gzip_types",
    "gzip_vary": "gzip_vary",
    "proxy_cache_path": "proxy_cache_path",
    "proxy_cache": "proxy_cache",
    "proxy_buffers": "proxy_buffers",
    "proxy_busy_buffers_size": "proxy_busy_buffers_size",
    "proxy_buffer_size": "proxy_buffer_size",
    "proxy_read_timeout": "proxy_read_timeout",
    "proxy_send_timeout": "proxy_send_timeout",
    "proxy_connect_timeout": "proxy_connect_timeout",
    "proxy_http_version": "proxy_http_version",
    "large_client_header_buffers": "large_client_header_buffers",
    "client_body_buffer_size": "client_body_buffer_size",
    "client_max_body_size": "client_max_body_size",
    "reset_timedout_connection": "reset_timedout_connection",
    "server_tokens": "server_tokens",
    "access_log": "access_log",
    "access_log_path": "access_log",
    "access_log_buffer": "access_log",
    "access_log_flush": "access_log",
    "error_log": "error_log",
    "error_log_path": "error_log",
    "upstream_keepalive": "keepalive",
    "upstream_keepalive_connections": "keepalive",
}


NGINX_SUGGESTION_KEY_ALIASES = {
    "worker_processes": ("processCount", "cpu.workers"),
    "worker_cpu_affinity": ("cpu.affinity",),
    "accept_mutex": ("events.accept_mutex",),
    "multi_accept": ("multiAccept", "events.multi_accept"),
    "tcp_nopush": ("tcpNoPush",),
    "tcp_nodelay": ("tcpNoDelay",),
    "ssl_ciphers": ("aesTls",),
    "access_log_path": ("access_log",),
    "error_log_path": ("error_log",),
    "upstream_keepalive": ("upstream_keepalive_connections",),
}


def _resolve_config_file_path(out_dir: Path, config_file: Dict[str, Any]) -> Optional[Path]:
    """Resolve the on-disk path for a generated config file."""
    raw_path = config_file.get("path", "")
    if not raw_path:
        return None

    path = Path(raw_path)
    if path.is_absolute():
        if path.exists():
            return path
        parts = list(path.parts)
        if "deploy" in parts:
            deploy_index = parts.index("deploy")
            relative_parts = parts[deploy_index + 1:]
            if relative_parts:
                return out_dir / "deploy" / Path(*relative_parts)
        return out_dir / "deploy" / path.name

    return out_dir / "deploy" / path


def _resolve_parameter_config_file(
    config_files: List[Dict[str, Any]],
    param: Dict[str, Any],
    out_dir: Path,
) -> tuple[Optional[Dict[str, Any]], Optional[Path]]:
    """Resolve which generated config file a parameter should modify."""
    location = str(param.get("location", ""))
    location_base = Path(location.split(" ", 1)[0]).name if location else ""

    for config_file in config_files:
        path = config_file.get("path", "")
        if "docker-compose" in path:
            continue
        candidate_path = _resolve_config_file_path(out_dir, config_file)
        if not candidate_path:
            continue
        if location_base and Path(path).name == location_base:
            return config_file, candidate_path

    for config_file in config_files:
        path = config_file.get("path", "")
        if "docker-compose" in path:
            continue
        candidate_path = _resolve_config_file_path(out_dir, config_file)
        if candidate_path:
            return config_file, candidate_path

    return None, None


def _infer_service_directive(target: str, param: Dict[str, Any]) -> Optional[str]:
    """Infer the concrete config directive that should be modified."""
    name = str(param.get("name", ""))
    format_str = str(param.get("format", "")).strip()

    if target == "nginx":
        if name in NGINX_OPTIMIZATION_DIRECTIVE_MAP:
            return NGINX_OPTIMIZATION_DIRECTIVE_MAP[name]
        format_tokens = format_str.replace("{", " ").replace("}", " ").split()
        if format_tokens and format_tokens[0] in {"http", "events", "server", "upstream"} and len(format_tokens) > 1:
            return format_tokens[1]
        if format_str.endswith(";"):
            return format_str.split()[0]

    if "=" in format_str:
        return format_str.split("=", 1)[0].strip().split()[-1]

    if format_str:
        return format_str.split()[0]

    return name or None


def _get_suggested_value_for_parameter(
    param_name: str,
    new_params: Dict[str, Any],
    target: str,
) -> tuple[Optional[str], Any]:
    """Resolve a suggested value for a config parameter, including nginx alias keys."""
    if param_name in new_params:
        return param_name, new_params[param_name]

    if target == "nginx":
        for alias in NGINX_SUGGESTION_KEY_ALIASES.get(param_name, ()):
            if alias in new_params:
                return alias, new_params[alias]

    return None, None


def _format_service_value(target: str, directive: str, current_value: Any, new_value: Any) -> str:
    """Format a new parameter value using target-specific config syntax."""
    def is_enabled(value: Any) -> bool:
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in {"1", "true", "on", "yes", "enabled"}

    if target == "nginx":
        if directive in {
            "sendfile",
            "tcp_nopush",
            "tcp_nodelay",
            "accept_mutex",
            "multi_accept",
            "ssl_session_tickets",
        }:
            return "on" if is_enabled(new_value) else "off"
        if directive == "keepalive_timeout" and isinstance(new_value, (int, float)):
            return f"{int(new_value)}s"
        return str(new_value)

    if target == "postgresql" and isinstance(current_value, str) and current_value.lower() in {"on", "off"}:
        return "on" if is_enabled(new_value) else "off"

    return str(new_value)


def _replace_service_directive(
    content: str,
    target: str,
    directive: str,
    config_value: str,
) -> tuple[str, bool]:
    """Replace a config directive in-place using the target's native syntax."""
    if target == "nginx":
        nginx_pattern = rf"^(\s*)({re.escape(directive)}\s+)([^;#]+)(;.*)$"
        if re.search(nginx_pattern, content, re.MULTILINE):
            replacement = rf"\g<1>\g<2>{config_value}\g<4>"
            return re.sub(nginx_pattern, replacement, content, flags=re.MULTILINE), True

    eq_pattern = rf"^(\s*)({re.escape(directive)}\s*=\s*).*$"
    if re.search(eq_pattern, content, re.MULTILINE):
        replacement = rf"\g<1>\g<2>{config_value}"
        return re.sub(eq_pattern, replacement, content, flags=re.MULTILINE), True

    apache_pattern = rf"^(\s*)({re.escape(directive)}\s+).*$"
    if re.search(apache_pattern, content, re.MULTILINE):
        replacement = rf"\g<1>\g<2>{config_value}"
        return re.sub(apache_pattern, replacement, content, flags=re.MULTILINE), True

    return content, False


def _get_primary_metric(metrics: Dict[str, float]) -> float:
    """Extract primary metric from benchmark results (higher is better)."""
    for pattern in METRIC_PRIORITY:
        for key, value in metrics.items():
            if pattern in key.lower():
                return value
    if metrics:
        return list(metrics.values())[0]
    return 0.0


def _build_optimization_prompt(
    target: str,
    current_params: Dict[str, Any],
    history: List[OptimizationIteration],
    best_iteration: Optional[OptimizationIteration],
    retrieval_params: Dict[str, Any],
    audit: Dict[str, Any],
    current_load: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str]:
    """Build LLM prompt for parameter suggestions."""
    # Build history summary
    history_text = ""
    if history:
        history_text = "## Benchmark History:\n"
        for iteration in history[-5:]:
            history_text += (
                f"- Iteration {iteration.iteration}: "
                f"{iteration.primary_metric:.2f} "
                f"({iteration.improvement_percent:+.1f}%)\n"
            )
        if best_iteration:
            history_text += f"\nBest: {best_iteration.primary_metric:.2f} (iteration {best_iteration.iteration})\n"

        if len(history) >= 2:
            history_text += "\n## Parameter Changes & Effects:\n"
            for i in range(1, len(history)):
                prev = history[i-1]
                curr = history[i]
                changes = []
                for k, v in curr.parameters.items():
                    if k in prev.parameters and prev.parameters[k] != v:
                        changes.append(f"{k}: {prev.parameters[k]} -> {v}")
                if changes:
                    effect = "improved" if curr.primary_metric > prev.primary_metric else "worsened"
                    history_text += f"- {', '.join(changes)} -> {effect} ({curr.improvement_percent:+.1f}%)\n"

    # Build parameter guidance
    critical_params = []
    recommended_params = []
    retrieval_param_data = retrieval_params.get("parameters", {})
    for name, param_info in retrieval_param_data.items():
        category = param_info.get("category", "recommended")
        summary = param_info.get("summary", {})
        guidance = summary.get("guidance", "")
        hint = guidance[:300].replace("\n", " ") if guidance else ""
        entry = f"- **{name}**: {hint}"
        if category == "critical":
            critical_params.append(entry)
        else:
            recommended_params.append(entry)

    guidance_text = "## Parameter Tuning Guide:\n"
    if critical_params:
        guidance_text += "\n### Critical Parameters (highest impact):\n"
        guidance_text += "\n".join(critical_params[:8]) + "\n"
    if recommended_params:
        guidance_text += "\n### Recommended Parameters:\n"
        guidance_text += "\n".join(recommended_params[:5]) + "\n"

    system_context = _get_system_context(audit)
    system_context_text = f"\n## System Hardware:\n{system_context}\n" if system_context else ""
    target_specific_constraints = ""

    if target == "nginx":
        target_specific_constraints = """
NGINX MEASUREMENT INVARIANTS:
- You may tune values aggressively.
- Keep the benchmark object stable: plain HTTP GET "/" must continue to return HTTP 200.
- Do NOT optimize by changing ports, adding/removing proxy backends, or changing request routing semantics.
"""

    # Add current system load if available
    if current_load:
        load_avg = current_load.get("load_average", {})
        mem = current_load.get("memory", {})
        cpu = current_load.get("cpu", {})
        load_text = "\n## Current System Load:\n"
        if load_avg:
            load_text += f"- Load Average: {load_avg.get('1min', 'N/A')} (1min), {load_avg.get('5min', 'N/A')} (5min), {load_avg.get('15min', 'N/A')} (15min)\n"
        if mem:
            load_text += f"- Memory Used: {mem.get('used_percent', 'N/A')}%\n"
        if cpu:
            load_text += f"- CPU: {cpu.get('idle_percent', 'N/A')}% idle, {cpu.get('iowait_percent', 'N/A')}% iowait\n"
        load_text += "\nNOTE: Consider current system load when suggesting parameter values. High load may require more conservative settings.\n"
        system_context_text += load_text

    system_prompt = f"""You are a performance tuning expert for {target}.
Your goal is to MAXIMIZE the primary_metric (higher = better) through systematic parameter tuning.

TUNING STRATEGY:
1. Change 2-4 parameters per iteration for meaningful exploration
2. Prioritize CRITICAL parameters first - they have the highest impact
3. Use the Parameter Tuning Guide to make INFORMED decisions, not random guesses
4. RESPECT HARDWARE LIMITS: e.g., --threads should not exceed CPU cores
5. If a change improved performance, try similar changes to related parameters
6. If a change worsened performance, try the OPPOSITE direction
7. Don't repeat parameter combinations that already failed
{target_specific_constraints}

OUTPUT FORMAT:
Respond ONLY with valid JSON. Include only parameters you want to CHANGE.
Example: {{"--threads": 8, "--cpu-used": 6}}"""

    user_prompt = f"""{system_context_text}## Current Configuration:
{json.dumps(current_params, indent=2)}

{history_text}

{guidance_text}

## Your Task:
Analyze the system hardware, benchmark history and parameter guide. Suggest 2-4 parameter changes that are likely to improve performance.

Think step by step:
1. What are the hardware constraints? (CPU cores, RAM)
2. Which parameters haven't been tuned yet?
3. Which critical parameters might have more headroom?
4. Based on the guide, what values should improve throughput/speed?

Respond with JSON only (parameters to change):"""

    return system_prompt, user_prompt


def _suggest_parameters_llm(
    target: str,
    config: Dict[str, Any],
    history: List[OptimizationIteration],
    best_iteration: Optional[OptimizationIteration],
    retrieval_params: Dict[str, Any],
    audit: Dict[str, Any],
    model: Optional[str],
    temperature: float,
    current_load: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Use LLM to suggest improved parameters based on benchmark history."""
    print(f"[optimization] Generating parameter suggestions with LLM...", flush=True)

    current_params = _get_current_parameters(config)
    system_prompt, user_prompt = _build_optimization_prompt(
        target, current_params, history, best_iteration, retrieval_params, audit, current_load
    )

    response = run_agent(
        agent_name="optimizer",
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        model=model,
        temperature=temperature,
        max_tool_loops=0,
        log_to_file=True,
    )

    text = response.get("text", "")

    try:
        json_match = re.search(r'\{[^{}]*\}', text, re.DOTALL)
        if json_match:
            suggestions = json.loads(json_match.group())
        else:
            suggestions = json.loads(text)

        print(f"[optimization] LLM suggested changes: {suggestions}", flush=True)
        return suggestions

    except json.JSONDecodeError as e:
        print(f"[optimization] Failed to parse LLM response as JSON: {e}", flush=True)
        print(f"[optimization] Response was: {text[:500]}", flush=True)
        return {}


# ---------------------------------------------------------------------------
# Parameter Injection
# ---------------------------------------------------------------------------

def _inject_parameters(
    config: Dict[str, Any],
    new_params: Dict[str, Any],
    tool_type: str,
    out_dir: Path,
) -> bool:
    """Inject new parameter values into configuration."""
    if not new_params:
        print("[optimization] No parameters to inject", flush=True)
        return False

    if tool_type == "cli":
        return _inject_cli_parameters(config, new_params, out_dir)
    else:
        return _inject_service_parameters(config, new_params, out_dir)


def _inject_cli_parameters(
    config: Dict[str, Any],
    new_params: Dict[str, Any],
    out_dir: Path,
) -> bool:
    """Update CLI parameters in configuration."""
    print(f"[optimization] Updating CLI parameters...", flush=True)

    for param in config.get("parameters", []):
        name = param.get("name", "").lstrip("-")
        for new_name, new_value in new_params.items():
            if name == new_name.lstrip("-"):
                param["value"] = new_value
                print(f"[optimization]   {name}: {param.get('value')} -> {new_value}", flush=True)

    config_path = out_dir / "agent_configuration.json"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)

    return True


def _inject_service_parameters(
    config: Dict[str, Any],
    new_params: Dict[str, Any],
    out_dir: Path,
) -> bool:
    """Inject parameters into service config files."""
    print(f"[optimization] Injecting parameters into config files...", flush=True)
    target = config.get("meta", {}).get("target", "")
    config_files = config.get("config_files", [])
    params_applied = 0

    for param in config.get("parameters", []):
        name = param.get("name")
        matched_name, suggested_value = _get_suggested_value_for_parameter(name, new_params, target)
        if matched_name is None:
            continue
        if not _is_runtime_optimizable_parameter(param, target):
            print(f"[optimization]   {name}: skipped (not safely optimizable at runtime)", flush=True)
            continue

        directive = _infer_service_directive(target, param)
        if not directive:
            print(f"[optimization]   {name}: could not infer directive", flush=True)
            continue

        config_file, config_path = _resolve_parameter_config_file(config_files, param, out_dir)
        if not config_file or not config_path or not config_path.exists():
            print(f"[optimization]   {name}: target config file not found", flush=True)
            continue

        with open(config_path, "r") as f:
            content = f.read()

        config_value = _format_service_value(target, directive, param.get("value"), suggested_value)
        updated_content, replaced = _replace_service_directive(content, target, directive, config_value)
        if not replaced:
            print(f"[optimization]   {name}: directive '{directive}' not found in {config_path.name}", flush=True)
            continue

        with open(config_path, "w") as f:
            f.write(updated_content)

        config_file["content"] = updated_content
        param["value"] = suggested_value
        param["format"] = (
            f"{directive} = {config_value}"
            if target != "nginx"
            else f"{directive} {config_value};"
        )
        params_applied += 1
        print(f"[optimization]   {name} <- {matched_name} -> {config_value} ({config_path.name})", flush=True)

    config_path = out_dir / "agent_configuration.json"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)

    if params_applied == 0:
        print("[optimization] No service parameters could be applied", flush=True)
        return False

    print(f"[optimization] Applied {params_applied} service parameter changes", flush=True)
    return True


# ---------------------------------------------------------------------------
# Service Management
# ---------------------------------------------------------------------------

def _restart_service(tool_type: str, out_dir: Path) -> bool:
    """Restart Docker service to apply new configuration."""
    if tool_type == "cli":
        return True

    print(f"[optimization] Restarting service...", flush=True)

    deploy_dir = out_dir / "deploy"
    compose_file = "docker-compose.yml"
    compose_path = deploy_dir / compose_file

    if not compose_path.exists():
        print(f"[optimization] docker-compose.yml not found: {compose_path}", flush=True)
        return False

    result = subprocess.run(
        ["docker-compose", "-f", compose_file, "restart"],
        capture_output=True,
        text=True,
        cwd=str(deploy_dir),
    )

    if result.returncode != 0:
        print(f"[optimization] Restart failed: {result.stderr}", flush=True)
        return False

    print("[optimization] Waiting for service to be healthy...", flush=True)
    for attempt in range(30):
        result = subprocess.run(
            ["docker-compose", "-f", compose_file, "ps"],
            capture_output=True,
            text=True,
            cwd=str(deploy_dir),
        )
        output_lower = result.stdout.lower()
        # Check for various healthy states: "healthy", "(running)", or "up X minutes/seconds"
        if "healthy" in output_lower or "(running)" in output_lower or " up " in output_lower:
            print(f"[optimization] Service is healthy", flush=True)
            return True
        time.sleep(2)

    print("[optimization] Service did not become healthy in time", flush=True)
    return False


# ---------------------------------------------------------------------------
# Benchmarking
# ---------------------------------------------------------------------------

def _run_benchmark(target: str, out_dir: Path) -> Dict[str, float]:
    """Run benchmarks and return metrics."""
    print(f"[optimization] Running benchmark for {target}...", flush=True)

    try:
        if target == "postgresql":
            from benchmarks.benchmark_postgresql import PostgreSQLBenchmark
            benchmark = PostgreSQLBenchmark(out_dir)
        elif target == "apache":
            from benchmarks.benchmark_apache import ApacheBenchmark
            benchmark = ApacheBenchmark(out_dir)
        elif target == "mysql-mariadb":
            from benchmarks.benchmark_mysql import MySQLBenchmark
            benchmark = MySQLBenchmark(out_dir)
        elif target == "libvpx":
            from benchmarks.benchmark_libvpx import LibvpxBenchmark
            benchmark = LibvpxBenchmark(out_dir)
        elif target == "x264":
            from benchmarks.benchmark_x264 import X264Benchmark
            benchmark = X264Benchmark(out_dir)
        elif target == "nginx":
            from benchmarks.benchmark_nginx import NginxBenchmark
            benchmark = NginxBenchmark(out_dir)
        else:
            print(f"[optimization] Unknown target: {target}", flush=True)
            return {}

        results = benchmark.execute()

        metrics = {}
        for result in results:
            if result.success:
                for key, value in result.metrics.items():
                    if isinstance(value, (int, float)):
                        metrics[f"{result.name}_{key}"] = value

        return metrics

    except Exception as e:
        print(f"[optimization] Benchmark error: {e}", flush=True)
        return {}


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def _save_iteration(iteration: OptimizationIteration, iterations_dir: Path) -> None:
    """Save iteration data for traceability."""
    iteration_path = iterations_dir / f"iteration_{iteration.iteration:03d}.json"
    with open(iteration_path, "w") as f:
        json.dump(iteration.to_dict(), f, indent=2)
    print(f"[optimization] Saved iteration to {iteration_path}", flush=True)


def _save_history(
    target: str,
    history: List[OptimizationIteration],
    best_iteration: Optional[OptimizationIteration],
    converged: bool,
    out_dir: Path,
) -> None:
    """Save complete optimization history."""
    history_path = out_dir / "optimization_history.json"
    data = {
        "target": target,
        "total_iterations": len(history),
        "best_iteration": best_iteration.iteration if best_iteration else None,
        "best_metrics": best_iteration.metrics if best_iteration else {},
        "best_primary_metric": best_iteration.primary_metric if best_iteration else 0,
        "converged": converged,
        "history": [h.to_dict() for h in history],
    }
    with open(history_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"[optimization] Saved history to {history_path}", flush=True)


def _has_converged(iterations_without_improvement: int, convergence_patience: int) -> bool:
    """Check if optimization has converged."""
    return iterations_without_improvement >= convergence_patience


# ---------------------------------------------------------------------------
# Main Optimization Loop
# ---------------------------------------------------------------------------

def run_optimization(
    target: str,
    out_dir: Path,
    max_iterations: int = 5,
    convergence_threshold: float = 0.01,
    convergence_patience: int = 2,
    model: Optional[str] = None,
    temperature: float = 0.7,
) -> None:
    """
    Run the optimization loop.

    Executes up to max_iterations:
    0. Load initial benchmark as iteration 0 (baseline)
    1. Suggest new parameters (LLM-based)
    2. Inject parameters
    3. Restart service (if needed)
    4. Run benchmark
    5. Record results
    6. Check convergence
    """
    print(f"\n{'='*60}", flush=True)
    print(f"[optimization] Starting optimization for {target}", flush=True)
    print(f"[optimization] Max iterations: {max_iterations}", flush=True)
    print(f"[optimization] Convergence threshold: {convergence_threshold*100:.1f}%", flush=True)

    config = _load_config(out_dir)
    retrieval_params = _load_retrieval_parameters(out_dir)
    audit = _load_audit(out_dir)

    deployment_mode = config.get("deployment", {}).get("mode", "docker-compose")
    tool_type = config.get("deployment", {}).get("tool_type", "service")

    print(f"[optimization] Deployment mode: {deployment_mode}", flush=True)
    print(f"[optimization] Tool type: {tool_type}", flush=True)
    print(f"{'='*60}\n", flush=True)

    # State
    history: List[OptimizationIteration] = []
    best_iteration: Optional[OptimizationIteration] = None
    iterations_without_improvement = 0
    config_backup: Optional[str] = None

    # Create iterations directory
    iterations_dir = out_dir / "optimization_iterations"
    iterations_dir.mkdir(parents=True, exist_ok=True)

    # Load initial benchmark as iteration 0 (baseline)
    initial_metrics = _load_initial_benchmark(out_dir)
    if initial_metrics:
        primary_metric = _get_primary_metric(initial_metrics)
        iteration_0 = OptimizationIteration(
            iteration=0,
            timestamp=datetime.now(timezone.utc).isoformat(),
            parameters=_get_current_parameters(config),
            metrics=initial_metrics,
            primary_metric=primary_metric,
            improvement_percent=0.0,
            best_so_far=True,
            # Baseline iteration - execution tracking (no errors for baseline)
            execution_success=True,
            execution_attempts=1,
            benchmark_success=True,
            recovery_attempts=0,
            config_versions=1,
            errors=None,
        )
        history.append(iteration_0)
        best_iteration = iteration_0
        _save_iteration(iteration_0, iterations_dir)
        print(f"[optimization] Loaded initial benchmark as iteration 0 (baseline)", flush=True)
        print(f"[optimization]   Primary metric: {primary_metric:.2f}", flush=True)
    else:
        print(f"[optimization] Warning: No initial benchmark found, starting from scratch", flush=True)

    for iteration_num in range(1, max_iterations + 1):
        print(f"\n--- Optimization Iteration {iteration_num}/{max_iterations} ---\n", flush=True)

        # Tracking for Forschungsfrage 1
        iteration_errors: List[Dict[str, Any]] = []
        iteration_attempts = 0
        iteration_recovery_attempts = 0
        iteration_config_versions = 1
        execution_success = True
        benchmark_success = True

        # Capture current system load before this iteration
        current_load = _capture_system_load()
        load_1min = current_load.get("load_average", {}).get("1min", "N/A")
        mem_used = current_load.get("memory", {}).get("used_percent", "N/A")
        print(f"[optimization] System load: {load_1min} (1min avg), {mem_used}% memory used", flush=True)

        # Step 1: Get parameter suggestions from LLM
        new_params = _suggest_parameters_llm(
            target, config, history, best_iteration, retrieval_params, audit, model, temperature, current_load
        )
        retry_count = 0
        max_retries = 2
        last_error = None

        while retry_count <= max_retries:
            if not new_params:
                print("[optimization] No parameter changes suggested, skipping injection", flush=True)
                break

            # Backup config before making changes (for services)
            if tool_type == "service":
                config_backup = _backup_config(config, out_dir)

            iteration_attempts += 1

            # Step 2: Inject parameters
            if not _inject_parameters(config, new_params, tool_type, out_dir):
                last_error = "Parameter injection failed"
                print(f"[optimization] {last_error}", flush=True)
                iteration_errors.append({
                    "phase": "parameter_injection",
                    "error": last_error,
                    "attempt": iteration_attempts,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                })
                execution_success = False
                if retry_count < max_retries:
                    print(f"[optimization] Retry {retry_count + 1}/{max_retries}: Asking LLM for fix...", flush=True)
                    current_params = _get_current_parameters(config)
                    new_params = _debug_error_with_llm(target, last_error, "Parameter injection", current_params, model, temperature)
                    retry_count += 1
                    iteration_recovery_attempts += 1
                    iteration_config_versions += 1
                    continue
                break

            # Step 3: Restart service
            if not _restart_service(tool_type, out_dir):
                last_error = "Service restart failed - config may be invalid"
                print(f"[optimization] {last_error}", flush=True)
                iteration_errors.append({
                    "phase": "service_restart",
                    "error": last_error,
                    "attempt": iteration_attempts,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                })
                execution_success = False

                if tool_type == "service" and config_backup:
                    _rollback_config(config, out_dir, config_backup)
                    _restart_service(tool_type, out_dir)
                    iteration_recovery_attempts += 1

                if retry_count < max_retries:
                    print(f"[optimization] Retry {retry_count + 1}/{max_retries}: Asking LLM for safer parameters...", flush=True)
                    current_params = _get_current_parameters(config)
                    new_params = _debug_error_with_llm(target, last_error, "Service restart after config change", current_params, model, temperature)
                    retry_count += 1
                    iteration_recovery_attempts += 1
                    iteration_config_versions += 1
                    continue
                break

            execution_success = True  # Made it through injection and restart
            break

        # Step 4: Run benchmark
        metrics = _run_benchmark(target, out_dir)

        if not metrics:
            last_error = "No benchmark metrics collected"
            print(f"[optimization] {last_error}", flush=True)
            iteration_errors.append({
                "phase": "benchmark",
                "error": last_error,
                "attempt": iteration_attempts,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })
            benchmark_success = False
            if tool_type == "service" and config_backup:
                print("[optimization] Rolling back config and restarting...", flush=True)
                _rollback_config(config, out_dir, config_backup)
                _restart_service(tool_type, out_dir)
                iteration_recovery_attempts += 1
            continue

        # Calculate primary metric and improvement
        primary_metric = _get_primary_metric(metrics)
        improvement = 0.0
        if best_iteration:
            improvement = (primary_metric - best_iteration.primary_metric) / max(best_iteration.primary_metric, 1e-10) * 100

        is_best = best_iteration is None or primary_metric > best_iteration.primary_metric

        iteration = OptimizationIteration(
            iteration=iteration_num,
            timestamp=datetime.now(timezone.utc).isoformat(),
            parameters=_get_current_parameters(config),
            metrics=metrics,
            primary_metric=primary_metric,
            improvement_percent=improvement,
            best_so_far=is_best,
            system_load=current_load,
            # Execution tracking for Forschungsfrage 1
            execution_success=execution_success,
            execution_attempts=iteration_attempts,
            benchmark_success=benchmark_success,
            recovery_attempts=iteration_recovery_attempts,
            config_versions=iteration_config_versions,
            errors=iteration_errors if iteration_errors else None,
        )

        history.append(iteration)
        if is_best:
            best_iteration = iteration
            if improvement >= convergence_threshold * 100:
                iterations_without_improvement = 0
            else:
                iterations_without_improvement += 1
        else:
            iterations_without_improvement += 1

        _save_iteration(iteration, iterations_dir)

        print(f"\n[optimization] Iteration {iteration_num} results:", flush=True)
        print(f"[optimization]   Primary metric: {primary_metric:.2f}", flush=True)
        print(f"[optimization]   Improvement: {improvement:+.2f}%", flush=True)
        print(f"[optimization]   Best so far: {is_best}", flush=True)

        if _has_converged(iterations_without_improvement, convergence_patience):
            print(f"\n[optimization] Converged after {iteration_num} iterations", flush=True)
            print(f"[optimization] No improvement for {convergence_patience} iterations", flush=True)
            break

    converged = _has_converged(iterations_without_improvement, convergence_patience)
    _save_history(target, history, best_iteration, converged, out_dir)

    print(f"\n{'='*60}", flush=True)
    print(f"[optimization] Optimization complete", flush=True)
    print(f"[optimization] Total iterations: {len(history)}", flush=True)
    if best_iteration:
        print(f"[optimization] Best iteration: {best_iteration.iteration}", flush=True)
        print(f"[optimization] Best primary metric: {best_iteration.primary_metric:.2f}", flush=True)
    print(f"{'='*60}\n", flush=True)


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------

def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Optimization agent that tunes configuration parameters based on benchmark results."
    )
    parser.add_argument("--model", default=None, help="LLM model to use")
    parser.add_argument("--temperature", type=float, default=0.7, help="LLM temperature")
    parser.add_argument("--max-iterations", type=int, default=5, help="Max optimization iterations")
    parser.add_argument("--convergence-threshold", type=float, default=0.01, help="Min improvement threshold")
    parser.add_argument("--convergence-patience", type=int, default=2, help="Iterations without improvement before stopping")

    args = parser.parse_args()

    out_dir = Path(OUT_DIR)

    # Load target from existing configuration
    config_path = out_dir / "agent_configuration.json"
    if not config_path.exists():
        print(f"[optimization] ERROR: No configuration found at {config_path}", flush=True)
        print(f"[optimization] Run the configuration agent first.", flush=True)
        return

    with open(config_path) as f:
        config = json.load(f)

    target = config.get("meta", {}).get("target", "unknown")

    print(f"[optimization] Starting optimization agent...", flush=True)
    print(f"[optimization] Target: {target}", flush=True)
    print(f"[optimization] Output directory: {OUT_DIR}", flush=True)

    run_optimization(
        target=target,
        out_dir=out_dir,
        max_iterations=args.max_iterations,
        convergence_threshold=args.convergence_threshold,
        convergence_patience=args.convergence_patience,
        model=args.model,
        temperature=args.temperature,
    )

    print("[optimization] Done!", flush=True)


if __name__ == "__main__":
    main()
