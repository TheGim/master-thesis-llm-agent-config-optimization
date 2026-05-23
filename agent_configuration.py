#!/usr/bin/env python3
"""
Configuration Agent (Modular)
=============================

This agent transforms planning, discovery, and retrieval data into concrete installation
and configuration commands. Uses modular prompts for deterministic generation.

Architecture:
1. Load inputs from previous agents (discovery, planning, retrieval)
2. Generate configuration in 6 sequential phases:
   - Phase 1: Deployment (mode, package manager)
   - Phase 2: Parameters (map plan parameters to config directives)
   - Phase 3: Config Files (generate complete config files)
   - Phase 4: Steps (install, configure commands)
   - Phase 5: Validation (validation checks)
   - Phase 6: Rollback (rollback procedures)
3. Support error recovery mode for failed execution steps
"""

import argparse
import json
import os
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

try:
    from ma_openai.wrapper import run_agent
except Exception:
    from wrapper import run_agent  # type: ignore

# Try to import RAG retrieval for error-based documentation lookup
try:
    from ma_rag import retrieve as rag_retrieve
    HAS_RAG = True
except Exception:
    HAS_RAG = False
    rag_retrieve = None  # type: ignore

# Import Docker config extractor for dynamic reference configs
try:
    from docker_config_extractor import extract_docker_default_config
    HAS_DOCKER_EXTRACTOR = True
except Exception:
    HAS_DOCKER_EXTRACTOR = False
    extract_docker_default_config = None  # type: ignore

# Import CLI tool functions from planning module
try:
    from agent_planning import build_cli_tool_guidance
    HAS_CLI_TOOLS = True
except Exception:
    HAS_CLI_TOOLS = False
    build_cli_tool_guidance = lambda x: ""  # type: ignore


def is_cli_from_deployment(deployment: dict) -> bool:
    """Check if deployment indicates this is a CLI tool (agent decides during planning)."""
    return deployment.get("tool_type") == "cli" if deployment else False

# Environment configuration
OUT_DIR = os.environ.get("MA_OUT_DIR", "out")
LOG_DIR = os.environ.get("MA_LOG_DIR", os.path.join(OUT_DIR, "logs"))

# Input file paths
DISCOVERY_PATH = os.path.join(OUT_DIR, "agent_discovery_audit.json")
PLAN_PATH = os.path.join(OUT_DIR, "agent_planning_plan.json")
RETRIEVAL_PATH = os.path.join(OUT_DIR, "agent_retrieval_parameters.json")

# Output file paths
CONFIG_OUTPUT = os.path.join(OUT_DIR, "agent_configuration.json")
CONFIG_LOG = os.path.join(LOG_DIR, "configuration.log")


# ---------------------------------------------------------------------------
# Utility Functions
# ---------------------------------------------------------------------------

def ensure_dirs() -> None:
    """Create output directories if they don't exist."""
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)


def read_json(path: str) -> Any:
    """Read JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str, data: Any) -> None:
    """Write JSON file with pretty formatting."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def append_log(header: str, payload: Any) -> None:
    """Append to configuration log file."""
    os.makedirs(os.path.dirname(CONFIG_LOG), exist_ok=True)
    with open(CONFIG_LOG, "a", encoding="utf-8") as f:
        f.write(f"\n{'='*60}\n{header}\n{'='*60}\n")
        if isinstance(payload, str):
            f.write(payload + "\n")
        else:
            f.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def safe_load_json(path: str, name: str) -> Optional[Dict[str, Any]]:
    """Safely load JSON file with error handling."""
    if not os.path.exists(path):
        print(f"[configuration] Warning: {name} not found at {path}", flush=True)
        return None
    try:
        return read_json(path)
    except Exception as e:
        print(f"[configuration] Error loading {name}: {e}", flush=True)
        return None


def extract_json_block(text: str) -> str:
    """Extract JSON from text that might contain markdown code fences.

    Also fixes common LLM mistakes like using backticks instead of quotes
    for JSON strings (JavaScript template literal syntax).
    """
    t = (text or "").strip()
    if t.startswith("```"):
        lines = t.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        t = "\n".join(lines).strip()

    # Fix backtick strings (JavaScript template literals) to proper JSON strings
    # Pattern: "key": `value` or "key": `multi\nline\nvalue`
    import re

    def fix_backtick_string(match: re.Match) -> str:
        """Convert backtick string to proper JSON string."""
        prefix = match.group(1)  # e.g., '"content": '
        content = match.group(2)  # the content between backticks
        # Escape special JSON characters in the content
        escaped = content.replace('\\', '\\\\').replace('"', '\\"').replace('\n', '\\n').replace('\r', '\\r').replace('\t', '\\t')
        return f'{prefix}"{escaped}"'

    # Match: "key": `...` (including multiline)
    t = re.sub(r'("[\w_]+"\s*:\s*)`([^`]*)`', fix_backtick_string, t, flags=re.DOTALL)

    first = t.find("{")
    last = t.rfind("}")
    if first != -1 and last != -1 and last > first:
        return t[first : last + 1].strip()
    return t


def utc_now_iso() -> str:
    """Get current UTC timestamp in ISO format."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


# ---------------------------------------------------------------------------
# Error-Based RAG Retrieval
# ---------------------------------------------------------------------------

def retrieve_error_documentation(
    target: str,
    error_message: str,
    n_results: int = 5,
) -> List[str]:
    """Retrieve documentation from RAG based on error message.

    Generates queries from the error to find relevant configuration guidance.
    """
    if not HAS_RAG or rag_retrieve is None:
        print("[configuration] RAG not available, skipping error retrieval", flush=True)
        return []

    # Extract key terms from error message for querying
    # Common patterns: "No MPM loaded", "directive X not allowed", "syntax error"
    queries = [
        f"{target} {error_message}",  # Direct error search
        f"{target} configuration best practices",  # General guidance
        f"{target} bare-metal setup Debian Ubuntu",  # Platform-specific
    ]

    # Add specific queries based on error patterns
    error_lower = error_message.lower()
    if "mpm" in error_lower:
        queries.append(f"{target} MPM module configuration")
    if "syntax" in error_lower:
        queries.append(f"{target} configuration file syntax")
    if "permission" in error_lower or "denied" in error_lower:
        queries.append(f"{target} file permissions configuration")
    if "not found" in error_lower or "no such file" in error_lower:
        queries.append(f"{target} required files dependencies")

    all_docs: List[str] = []
    seen: set = set()

    for query in queries[:4]:  # Limit to 4 queries
        try:
            result = rag_retrieve(
                query=query,
                n_results=n_results,
                software=target,
            )
            documents = result.get("documents", [])
            for doc_group in documents:
                for doc in doc_group:
                    if doc and doc.strip() and doc not in seen:
                        seen.add(doc)
                        all_docs.append(doc.strip())
        except Exception as e:
            print(f"[configuration] RAG query failed: {e}", flush=True)
            continue

    print(f"[configuration] Retrieved {len(all_docs)} documentation snippets for error analysis", flush=True)
    return all_docs[:10]  # Limit total results


# ---------------------------------------------------------------------------
# Configuration Context
# ---------------------------------------------------------------------------

@dataclass
class ConfigContext:
    """Context data for configuration generation."""
    discovery: Optional[Dict[str, Any]]
    plan: Optional[Dict[str, Any]]
    retrieval: Optional[Dict[str, Any]]
    target: str
    goal_profile: str
    deployment_mode: str
    package_manager: Optional[str]
    os_id: str
    os_like: str
    working_dir: str
    optimization_context: Optional[Dict[str, Any]] = None


def build_context(working_dir: str) -> ConfigContext:
    """Build configuration context from input files."""
    discovery = safe_load_json(DISCOVERY_PATH, "discovery")
    plan = safe_load_json(PLAN_PATH, "plan")
    retrieval = safe_load_json(RETRIEVAL_PATH, "retrieval")

    # Extract target and goal
    target = "unknown"
    goal_profile = "high-performance"

    if plan and "meta" in plan:
        target = plan["meta"].get("target", target)
        goal_profile = plan["meta"].get("goal_profile", goal_profile)

    if target == "unknown" and discovery and "target" in discovery:
        t = discovery["target"]
        if isinstance(t, dict):
            target = t.get("name", target)
        elif isinstance(t, str):
            target = t

    # Extract deployment mode
    deployment_mode = "bare-metal"
    if plan and "deployment" in plan:
        deployment_mode = plan["deployment"].get("mode", deployment_mode)

    # Extract package manager
    package_manager = None
    if discovery and "pkg_managers" in discovery:
        for pm in ["apt", "dnf", "yum", "zypper", "pacman", "apk"]:
            if discovery["pkg_managers"].get(pm) is True:
                package_manager = pm
                break

    # Extract OS info
    os_id = "unknown"
    os_like = "unknown"
    if discovery and "os" in discovery:
        os_id = discovery["os"].get("id", os_id)
        os_like = discovery["os"].get("id_like", os_like)

    # Load optimization context if available
    optimization_context = None
    opt_context_str = os.environ.get("MA_OPTIMIZATION_CONTEXT")
    if opt_context_str:
        try:
            optimization_context = json.loads(opt_context_str)
            print(f"[configuration] Loaded optimization context (iteration {optimization_context.get('optimization_iteration', '?')})", flush=True)
        except json.JSONDecodeError:
            print("[configuration] Warning: Could not parse optimization context", flush=True)

    return ConfigContext(
        discovery=discovery,
        plan=plan,
        retrieval=retrieval,
        target=target,
        goal_profile=goal_profile,
        deployment_mode=deployment_mode,
        package_manager=package_manager,
        os_id=os_id,
        os_like=os_like,
        working_dir=working_dir,
        optimization_context=optimization_context,
    )


# ---------------------------------------------------------------------------
# Target-Specific Guards
# ---------------------------------------------------------------------------

NGINX_BACKEND_DIRECTIVES = (
    "proxy_pass",
    "fastcgi_pass",
    "uwsgi_pass",
    "scgi_pass",
    "grpc_pass",
    "memcached_pass",
)


def _extract_nginx_listen_ports(config_text: str) -> tuple[List[int], List[int]]:
    """Extract HTTP and HTTPS listen ports from nginx config text."""
    http_ports: List[int] = []
    https_ports: List[int] = []

    for raw_line in config_text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or not line.startswith("listen"):
            continue

        match = re.search(
            r"\blisten\s+(?:(?:\[[0-9a-fA-F:]+\]|[0-9.]+):)?(?P<port>\d+)\b",
            line,
        )
        if not match:
            continue

        port = int(match.group("port"))
        target = https_ports if re.search(r"\bssl\b|\bquic\b", line) else http_ports
        if port not in target:
            target.append(port)

    return http_ports, https_ports


def _extract_compose_port_mappings(compose_text: str) -> List[tuple[int, int]]:
    """Extract host/container port mappings from docker-compose text."""
    mappings: List[tuple[int, int]] = []

    for match in re.finditer(r'["\']?(?P<host>\d+):(?P<container>\d+)(?:/\w+)?["\']?', compose_text):
        host_port = int(match.group("host"))
        container_port = int(match.group("container"))
        mapping = (host_port, container_port)
        if mapping not in mappings:
            mappings.append(mapping)

    return mappings


def _infer_nginx_http_port(
    config_files: List[Dict[str, Any]],
    discovery_ports: Optional[List[int]] = None,
) -> int:
    """Infer the host HTTP port that nginx validation should probe."""
    http_ports: List[int] = []
    compose_mappings: List[tuple[int, int]] = []

    for config_file in config_files:
        path = config_file.get("path", "")
        content = config_file.get("content", "")
        if not content:
            continue

        if path.endswith("docker-compose.yml"):
            compose_mappings.extend(_extract_compose_port_mappings(content))
            continue

        if path.endswith(".conf") or path.endswith("nginx.conf"):
            file_http_ports, _ = _extract_nginx_listen_ports(content)
            for port in file_http_ports:
                if port not in http_ports:
                    http_ports.append(port)

    for host_port, container_port in compose_mappings:
        if not http_ports or container_port in http_ports:
            return host_port

    if http_ports:
        return http_ports[0]

    if discovery_ports:
        for port in discovery_ports:
            if isinstance(port, int):
                return port

    return 80


def _nginx_http_200_command(port: int) -> str:
    """Build a strict nginx HTTP health check that requires status 200."""
    return (
        "set -e\n"
        f"code=$(curl -sS -o /dev/null -w '%{{http_code}}' --max-time 5 http://127.0.0.1:{port}/ || true)\n"
        f'if [ "$code" = "200" ]; then\n'
        '  echo "Received HTTP status: $code"\n'
        "else\n"
        f'  echo "Expected HTTP 200 on port {port}, got: ${{code:-<no response>}}" >&2\n'
        "  exit 1\n"
        "fi"
    )


def _enforce_nginx_steps(
    steps: List[Dict[str, Any]],
    config_files: List[Dict[str, Any]],
    discovery_ports: Optional[List[int]] = None,
) -> List[Dict[str, Any]]:
    """Enforce a strict HTTP 200 validation step for nginx runs."""
    port = _infer_nginx_http_port(config_files, discovery_ports)
    health_command = _nginx_http_200_command(port)
    configure_dependencies = [
        step["id"]
        for step in steps
        if step.get("id") and step.get("phase") == "configure"
    ]

    updated_steps: List[Dict[str, Any]] = []
    replaced_http_validate = False

    for step in steps:
        command = step.get("command", "")
        expected = step.get("expected_result", "")
        description = step.get("description", "")
        is_http_validate = (
            step.get("phase") == "validate"
            and "curl" in command
            and "http://" in command
            and "https://" not in command
        )

        if is_http_validate:
            strict_step = dict(step)
            strict_step["command"] = health_command
            strict_step["description"] = (
                f"Request HTTP on port {port} and require nginx to return 200 on /"
            )
            strict_step["expected_result"] = f"HTTP status 200 on port {port}"
            strict_step["on_error"] = "stop"
            strict_step["dependencies"] = configure_dependencies
            updated_steps.append(strict_step)
            replaced_http_validate = True
            continue

        if "502" in command or "502" in expected or "502" in description:
            continue

        updated_steps.append(step)

    if not replaced_http_validate:
        updated_steps.append({
            "id": f"validate-http-health-{port}",
            "phase": "validate",
            "description": f"Request HTTP on port {port} and require nginx to return 200 on /",
            "command": health_command,
            "expected_result": f"HTTP status 200 on port {port}",
            "on_error": "stop",
            "dependencies": configure_dependencies,
        })

    return updated_steps


def _enforce_nginx_validation_checks(
    validation: Dict[str, Any],
    config_files: List[Dict[str, Any]],
    discovery_ports: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Replace nginx validation checks with strict deterministic checks."""
    port = _infer_nginx_http_port(config_files, discovery_ports)
    checks = [
        {
            "name": "nginx_container_running",
            "command": "docker ps --filter name=nginx --filter status=running -q | grep -q .",
            "expected_output": "Container ID of the running nginx container",
            "required": True,
        },
        {
            "name": f"nginx_http_200_port_{port}",
            "command": _nginx_http_200_command(port),
            "expected_output": f"HTTP status 200 on port {port}",
            "required": True,
        },
    ]

    enforced = dict(validation or {})
    enforced["checks"] = checks
    return enforced


def _validate_nginx_configuration(config: Dict[str, Any]) -> List[str]:
    """Return nginx-specific validation warnings for non-comparable benchmark setups."""
    warnings: List[str] = []
    config_files = config.get("config_files", [])
    combined_content = "\n".join(str(cf.get("content", "")) for cf in config_files)
    combined_steps = "\n".join(
        "\n".join(
            str(step.get(field, ""))
            for field in ("id", "description", "command", "expected_result")
        )
        for step in config.get("steps", [])
    )
    validation_checks = config.get("validation", {}).get("checks", [])
    combined_validation = "\n".join(
        "\n".join(str(check.get(field, "")) for field in ("name", "command", "expected_output"))
        for check in validation_checks
    )

    if any(directive in combined_content for directive in NGINX_BACKEND_DIRECTIVES):
        warnings.append(
            "nginx config uses upstream/backend directives on the benchmarked server. "
            "For comparable measurements, '/' must be served directly by nginx with HTTP 200."
        )

    if "502" in combined_steps or "502" in combined_validation:
        warnings.append(
            "nginx validation accepts HTTP 502. Only HTTP 200 on '/' counts as a valid benchmarkable deployment."
        )

    required_http_200 = any(
        check.get("required", True) and "HTTP status 200" in str(check.get("expected_output", ""))
        for check in validation_checks
    )
    if not required_http_200:
        warnings.append(
            "nginx validation is missing a required HTTP 200 health check for the benchmark endpoint."
        )

    return warnings


# ---------------------------------------------------------------------------
# Phase 1: Deployment Prompt
# ---------------------------------------------------------------------------

def build_deployment_prompt(ctx: ConfigContext) -> str:
    """Build prompt for Phase 1: Deployment mode and package manager."""
    discovery_snippet = {}
    installed_info = {}
    ports_in_use = {}

    if ctx.discovery:
        discovery_snippet = {
            "os": ctx.discovery.get("os", {}),
            "pkg_managers": ctx.discovery.get("pkg_managers", {}),
            "environment": ctx.discovery.get("environment", {}),
        }
        installed_info = ctx.discovery.get("installed", {})
        ports_in_use = ctx.discovery.get("ports", {})

    plan_deployment = {}
    if ctx.plan and "deployment" in ctx.plan:
        plan_deployment = ctx.plan["deployment"]

    return f"""You are a deployment configuration agent.

CONTEXT:
- Target software: {ctx.target}
- Goal profile: {ctx.goal_profile}

DISCOVERY DATA:
- OS & Package Managers: {json.dumps(discovery_snippet, indent=2)}
- Already installed: {json.dumps(installed_info)}
- Ports in use: {json.dumps(list(ports_in_use.keys()))}

PLAN DEPLOYMENT:
{json.dumps(plan_deployment, indent=2)}

TASK: Determine the deployment mode and package manager.

RULES:
- Determine if the target is a CLI tool or a long-running service:
  - CLI tools (compression, encoding, processing utilities) MUST use bare-metal
    - These are invoked on-demand, not daemons - containers add unnecessary overhead
  - Long-running services (web servers, databases): PREFER docker-compose if Docker is available
    - Docker provides isolation and avoids conflicts with system packages
    - Easier to configure from scratch without system config conflicts
    - Only use bare-metal if explicitly required or Docker unavailable
- Check discovery.environment.container.docker - if true, strongly prefer docker/docker-compose
- Check discovery.pkg_managers to determine available package managers
- Match the deployment mode from the plan if specified
- Consider what's already installed - if conflicts exist, docker is safer
- For bare-metal: use systemctl, package manager
- For docker: use docker run or docker-compose

OUTPUT (JSON only, no explanations):
{{
  "deployment": {{
    "mode": "bare-metal" | "docker" | "docker-compose",
    "package_manager": "apt" | "dnf" | "yum" | null,
    "rationale": "<brief explanation of choice>"
  }}
}}"""


# ---------------------------------------------------------------------------
# Phase 2: Parameters Prompt
# ---------------------------------------------------------------------------

def build_parameters_prompt(ctx: ConfigContext, deployment: Dict[str, Any]) -> str:
    """Build prompt for Phase 2: Map plan parameters to config directives."""
    plan_params = []
    if ctx.plan:
        plan_params = ctx.plan.get("parameters", {}).get("critical", [])
        plan_params += ctx.plan.get("parameters", {}).get("recommended", [])

    retrieval_summary = {}
    if ctx.retrieval and "parameters" in ctx.retrieval:
        for name, data in ctx.retrieval["parameters"].items():
            if isinstance(data, dict) and "summary" in data:
                retrieval_summary[name] = data["summary"]

    # Extract resources for sizing decisions
    resources = {}
    system_load = {}
    if ctx.discovery:
        resources = ctx.discovery.get("resources", {})
        system_load = ctx.discovery.get("system_load", {})

    # Build system load context string
    system_load_text = ""
    if system_load:
        load_avg = system_load.get("load_average", {})
        mem = system_load.get("memory", {})
        system_load_text = f"""
CURRENT SYSTEM LOAD (at discovery time):
- Load Average: {load_avg.get('1min', 'N/A')} (1min), {load_avg.get('5min', 'N/A')} (5min)
- Memory Used: {mem.get('used_percent', 'N/A')}%

NOTE: If system is under high load, prefer conservative buffer sizes and connection limits.
"""

    # CLI tools have different parameter handling
    if is_cli_from_deployment(deployment):
        cli_guidance = build_cli_tool_guidance(ctx.target)

        return f"""You are a parameter mapping agent for CLI tools.

CONTEXT:
- Target software: {ctx.target}
- Plan parameters: {json.dumps(plan_params, indent=2)}

SYSTEM RESOURCES:
{json.dumps(resources, indent=2)}
{system_load_text}

{cli_guidance}

TASK: Map planning parameters to CLI tool command-line flags.

RULES FOR CLI TOOLS:
- {ctx.target} is a CLI tool - parameters are passed as command-line flags
- Use ONLY the valid parameters listed above
- Location should be "command-line" for all parameters
- Format should show the actual flag (e.g., "--preset veryslow" or "--threads 12")
- threads: Set to number of CPU cores ({resources.get('cpu', {}).get('logical_cpus', 'auto')}) for parallel processing

OUTPUT (JSON only, no explanations):
{{
  "parameters": [
    {{
      "name": "<parameter name from CLI tool list>",
      "category": "critical" | "recommended",
      "value": "<concrete value>",
      "location": "command-line",
      "format": "<command-line flag, e.g. '--preset veryslow'>"
    }}
  ]
}}"""

    # Build optimization section if context available
    optimization_section = ""
    if ctx.optimization_context:
        opt = ctx.optimization_context
        optimization_section = f"""
OPTIMIZATION FEEDBACK (from previous benchmark runs):
- This is optimization iteration: {opt.get('optimization_iteration', 1)}
- Best metrics so far: {json.dumps(opt.get('best_metrics', {}), indent=2)}
- Best parameters so far: {json.dumps(opt.get('best_parameters', {}), indent=2)}
- Recent trial results:
{json.dumps(opt.get('recent_trials', []), indent=2)}
- Suggested parameter changes:
{json.dumps(opt.get('suggested_changes', {}), indent=2)}

OPTIMIZATION RULES:
- Analyze the recent_trials to understand which parameter values led to better performance
- The suggested_changes come from Bayesian optimization - consider them seriously
- Try to IMPROVE on the best_parameters by adjusting values in the direction that showed improvement
- If a parameter change improved performance, try going further in that direction
- If a parameter change hurt performance, try the opposite direction or a different value
- Balance exploration (trying new values) with exploitation (improving known good values)
"""

    return f"""You are a parameter mapping agent.

CONTEXT:
- Target software: {ctx.target}
- Deployment mode: {deployment.get("mode", "bare-metal")}
- Plan parameters: {json.dumps(plan_params, indent=2)}
- Retrieval guidance: {json.dumps(retrieval_summary, indent=2)}

SYSTEM RESOURCES (use for sizing decisions):
{json.dumps(resources, indent=2)}
{system_load_text}{optimization_section}
TASK: Map planning parameters to concrete configuration values.

RULES:
- Use retrieval guidance to determine optimal values
- SIZE parameters based on SYSTEM RESOURCES:
  - worker_processes/threads: based on logical_cpus
  - connections/buffers: based on memory
- CRITICAL: Use the NATIVE configuration syntax for {ctx.target}
  - Each software has its own config format - do NOT mix syntaxes
  - Apache httpd: uses directives like "ServerRoot", "Listen", "<VirtualHost>", "<Directory>" blocks
  - nginx: uses directives like "worker_processes", "events {{}}", "http {{}}", "server {{}}" blocks
  - MySQL/MariaDB: uses [mysqld] sections with key=value format
  - PostgreSQL: uses key = value format in postgresql.conf
  - Do NOT use nginx syntax (like "worker_connections;") for Apache
  - Do NOT use Apache syntax (like "<VirtualHost>") for nginx
- For docker: use environment variables or config mounts
- If OPTIMIZATION FEEDBACK is provided, use it to select improved parameter values

OUTPUT (JSON only, no explanations):
{{
  "parameters": [
    {{
      "name": "<parameter name>",
      "category": "critical" | "recommended",
      "value": "<concrete value>",
      "location": "<config file path or env var>",
      "format": "<how to set this, e.g. 'worker_processes 4;'>"
    }}
  ]
}}"""


# ---------------------------------------------------------------------------
# Phase 3: Config Files Prompt
# ---------------------------------------------------------------------------

def build_config_files_prompt(ctx: ConfigContext, deployment: Dict[str, Any], parameters: List[Dict[str, Any]]) -> str:
    """Build prompt for Phase 3: Generate complete config files."""
    # Check if this is a CLI tool - they don't have config files
    if is_cli_from_deployment(deployment):
        # CLI tools have NO config files - parameters are passed via command line
        # The benchmark reads parameters directly from agent_configuration.json
        return f"""You are a configuration generator for CLI tools.

{ctx.target.upper()} IS A CLI TOOL - NOT A SERVICE!
CLI tools do NOT have configuration files. They are invoked with command-line flags.
The benchmark will read parameters directly from agent_configuration.json.

OUTPUT (JSON only, no explanations):
{{
  "config_files": []
}}"""

    # Extract resources for sizing in config files
    resources = {}
    system_load = {}
    if ctx.discovery:
        resources = ctx.discovery.get("resources", {})
        system_load = ctx.discovery.get("system_load", {})

    # Build system load context string
    system_load_text = ""
    if system_load:
        load_avg = system_load.get("load_average", {})
        mem = system_load.get("memory", {})
        system_load_text = f"""
CURRENT SYSTEM LOAD (at discovery time):
- Load Average: {load_avg.get('1min', 'N/A')} (1min), {load_avg.get('5min', 'N/A')} (5min)
- Memory Used: {mem.get('used_percent', 'N/A')}%

NOTE: If system is under high load, prefer conservative buffer sizes and connection limits.
"""

    # Build Docker reference section dynamically if Docker deployment
    docker_reference_section = ""
    docker_env_section = ""
    target_specific_rules = ""
    deployment_mode = deployment.get("mode", "bare-metal")
    if deployment_mode in ("docker", "docker-compose") and HAS_DOCKER_EXTRACTOR and extract_docker_default_config:
        default_config = extract_docker_default_config(ctx.target)
        if default_config:
            docker_reference_section = f"""
REFERENCE: DEFAULT CONFIG FROM DOCKER IMAGE
============================================
Below is the DEFAULT working configuration from the {ctx.target} Docker image.
Use this as your BASE STRUCTURE - it contains all required directives.
Add your performance parameters to this base, do not start from scratch.

```
{default_config}
```

CRITICAL: Your config MUST include the essential elements from the reference above.
Do NOT generate a minimal config - use the reference as your starting point.

"""

        # Also fetch Docker environment variable documentation
        try:
            from docker_config_extractor import extract_docker_env_docs
            env_docs = extract_docker_env_docs(ctx.target)
            if env_docs:
                docker_env_section = f"""
DOCKER ENVIRONMENT VARIABLES (OFFICIAL DOCUMENTATION)
======================================================
Below are the OFFICIAL environment variables for the {ctx.target} Docker image.
Use ONLY these variable names in docker-compose.yml - do NOT invent your own!

{env_docs}

CRITICAL ENVIRONMENT VARIABLE RULES:
- Use the EXACT variable names from the documentation above
- MariaDB: Use MARIADB_ROOT_PASSWORD or MARIADB_ALLOW_EMPTY_ROOT_PASSWORD (NOT MYSQLD_*)
- MySQL: Use MYSQL_ROOT_PASSWORD or MYSQL_ALLOW_EMPTY_PASSWORD (NOT MYSQLD_*)
- PostgreSQL: Use POSTGRES_PASSWORD or POSTGRES_HOST_AUTH_METHOD (NOT POSTGRESQL_*)
- Invalid environment variables will cause container startup failures!

"""
        except Exception as e:
            print(f"[config] Warning: Could not fetch Docker env docs: {e}", flush=True)

    if ctx.target == "nginx":
        target_specific_rules = """
NGINX BENCHMARK COMPATIBILITY RULES:
- The benchmark measures plain HTTP GET requests to "/" on the configured HTTP port.
- The HTTP endpoint MUST return HTTP 200 on "/" without depending on an external or dummy upstream.
- Serve benchmark traffic directly from nginx itself, ideally via local static content such as:
    location / {
        root /usr/share/nginx/html;
        index index.html index.htm;
    }
- Do NOT use proxy_pass, fastcgi_pass, uwsgi_pass, scgi_pass, grpc_pass, or auth_request on the benchmarked "/" path.
- If port 80 is unavailable, you may change the HTTP listen port, but the response semantics on "/" must stay the same.
- If you enable TLS on another port, keep the HTTP benchmark endpoint working separately with HTTP 200.
- Do NOT invent placeholder backends like 127.0.0.1:8081 just to make the config look complete.
"""

    return f"""You are a configuration file generator.

CONTEXT:
- Target software: {ctx.target}
- Deployment mode: {deployment.get("mode", "bare-metal")}
- Working directory: {ctx.working_dir}
- Parameters to include: {json.dumps(parameters, indent=2)}

SYSTEM RESOURCES (use for sizing in config):
{json.dumps(resources, indent=2)}
{system_load_text}
TASK: Generate COMPLETE, FUNCTIONAL configuration files.

CRITICAL RULES:
- CRITICAL: Use the CORRECT NATIVE configuration syntax for {ctx.target}
- Each software has its own config format - research and use the correct one
- Do NOT mix syntaxes between different software (e.g., no nginx syntax for Apache)

BARE-METAL CONFIGURATION STRATEGY:
For bare-metal mode on Debian/Ubuntu, EXTEND the existing system config:
- Create a supplementary config file with just your tuning parameters
- Let the system's existing config handle modules, logging, ports, etc.
- This avoids breaking the system's modular configuration structure
- NEVER try to change/switch modules that are already loaded (e.g., don't switch Apache MPM)

Examples of this approach:
- Apache: create custom-performance.conf for /etc/apache2/conf-available/ (enable with a2enconf)
  - Do NOT use a2enmod/a2dismod to change MPM - use the existing one (usually mpm_event)
  - Wrap MPM settings in <IfModule mpm_event_module> to work with whatever is active
- nginx: can replace nginx.conf since it's typically a single file
- MySQL: create custom.cnf for /etc/mysql/conf.d/
- PostgreSQL: can modify postgresql.conf or use conf.d includes

DOCKER CONFIGURATION STRATEGY:
For docker/docker-compose mode, generate COMPLETE standalone config files:
- The container has no pre-existing config, so provide everything needed
- Include all necessary settings, modules, ports, etc.
- Do NOT use system paths (like /var/log/apache2/) - use Docker image paths

CRITICAL - MOUNT CONFIG FILES IN DOCKER-COMPOSE.YML:
When you generate config files, you MUST mount them in docker-compose.yml!
If you don't mount the config file, your settings will NOT be applied!

SOFTWARE-SPECIFIC DOCKER CONFIG MOUNT RULES:
=============================================

NGINX:
  volumes:
    - ./nginx.conf:/etc/nginx/nginx.conf:ro
  # Simple mount, no special handling needed

APACHE/HTTPD:
  volumes:
    - ./httpd.conf:/usr/local/apache2/conf/httpd.conf:ro
  # Use /usr/local/apache2/ paths (NOT /etc/apache2/)
  # Config MUST include: LoadModule mpm_event_module, ServerRoot, Listen directive

MARIADB:
  volumes:
    - ./mariadb.cnf:/etc/mysql/my.cnf:ro
  environment:
    MARIADB_ROOT_PASSWORD: yourpassword  # or MARIADB_ALLOW_EMPTY_ROOT_PASSWORD: "yes"
  # Config uses [mysqld] section syntax

MYSQL:
  volumes:
    - ./mysql.cnf:/etc/mysql/my.cnf:ro
  environment:
    MYSQL_ROOT_PASSWORD: yourpassword  # or MYSQL_ALLOW_EMPTY_PASSWORD: "yes"
  # Config uses [mysqld] section syntax

POSTGRESQL - SPECIAL HANDLING REQUIRED:
  volumes:
    - ./postgresql.conf:/etc/postgresql/postgresql.conf:ro   # NOT /var/lib/postgresql/data/!
  command: postgres -c config_file=/etc/postgresql/postgresql.conf
  environment:
    POSTGRES_PASSWORD: yourpassword
  # PostgreSQL initializes /var/lib/postgresql/data/ itself - CANNOT mount config there!
  # The 'command' directive is MANDATORY - without it PostgreSQL IGNORES your config!

REDIS:
  volumes:
    - ./redis.conf:/usr/local/etc/redis/redis.conf:ro
  command: redis-server /usr/local/etc/redis/redis.conf
  # Redis also needs explicit command to use custom config

DOCKER CONFIG FILE RULES:
- Do NOT use paths that don't exist in the container (e.g., /var/log/mariadb/ does NOT exist!)
- For logging: Use the container's default log path OR disable file logging (logs go to 'docker logs')
- Do NOT use '!includedir' for system paths - Docker containers have different directory structures
- Keep config files self-contained - don't rely on system config includes
{docker_reference_section}{docker_env_section}GENERAL RULES:
- Do NOT reference files that don't exist (e.g., SSL certs)
- Use HTTP only unless you generate self-signed certs
- Include comments explaining parameter choices
- Apply the PARAMETERS with their specified values
- Size buffers and limits based on SYSTEM RESOURCES
{target_specific_rules}

ABSOLUTELY NO PLACEHOLDER TEXT:
- The "content" field MUST contain the FULL, ACTUAL, VALID file content
- Do NOT use phrases like "<content ... as shown above>", "<corrected content>", or similar
- Do NOT reference other sections with "as shown above" or "as described earlier"
- Every config file must be COMPLETE and ready to be written directly to disk
- If you are unsure what content to generate, generate a valid minimal config - NEVER a placeholder

FILE PATH RULES (CRITICAL):
- ALL config file paths MUST be inside the working directory: {ctx.working_dir}
- Do NOT use system paths like /etc/apache2/, /etc/nginx/, /etc/mysql/
- For bare-metal: the steps will copy files from working_dir to system paths with sudo
- For docker: the docker-compose.yml will mount files from working_dir into the container

For docker-compose mode, generate a complete docker-compose.yml in the working directory.
IMPORTANT: Always include 'container_name: {ctx.target}' in the docker-compose.yml service definition.
This ensures predictable container names for validation steps.

OUTPUT (JSON only, no explanations):
{{
  "config_files": [
    {{
      "path": "<absolute file path>",
      "content": "<complete file content>",
      "mode": "0644",
      "owner": "root:root",
      "backup": true
    }}
  ]
}}"""


# ---------------------------------------------------------------------------
# Phase 4: Steps Prompt
# ---------------------------------------------------------------------------

def build_steps_prompt(ctx: ConfigContext, deployment: Dict[str, Any], config_files: List[Dict[str, Any]]) -> str:
    """Build prompt for Phase 4: Generate installation and configuration steps."""
    mode = deployment.get("mode", "bare-metal")
    pkg_manager = deployment.get("package_manager", "apt")

    # Check what's already installed
    already_installed = {}
    ports_in_use = {}
    dependencies = {}
    running_containers = []

    virtualization = ""
    if ctx.discovery:
        already_installed = {
            "docker": ctx.discovery.get("environment", {}).get("container", {}).get("docker", False),
            "target_package": ctx.discovery.get("installed", {}).get("package", False),
            "target_binary": ctx.discovery.get("installed", {}).get("binary", False),
        }
        ports_in_use = ctx.discovery.get("ports", {})
        dependencies = ctx.discovery.get("dependencies", {})
        running_containers = ctx.discovery.get("environment", {}).get("container", {}).get("running_containers", [])
        virtualization = ctx.discovery.get("environment", {}).get("virtualization", "")

    # CLI tools only need install step if not already installed
    if is_cli_from_deployment(deployment):
        target_installed = already_installed.get("target_binary", False) or already_installed.get("target_package", False)

        if target_installed:
            # Already installed - no steps needed
            return f"""You are an installation step generator for CLI tools.

{ctx.target.upper()} IS A CLI TOOL that is ALREADY INSTALLED.
No installation steps needed.

OUTPUT (JSON only, no explanations):
{{
  "steps": []
}}"""
        else:
            # Not installed - generate install step
            return f"""You are an installation step generator for CLI tools.

CONTEXT:
- Target software: {ctx.target}
- Package manager: {pkg_manager}
- Already installed: NO

{ctx.target.upper()} IS A CLI TOOL - NOT A SERVICE!
CLI tools need ONLY an installation step, nothing else:
- No config file deployment (CLI tools use command-line flags)
- No service restart (CLI tools are not daemons)
- No port validation (CLI tools don't listen on ports)

TASK: Generate ONE install step to install {ctx.target}.

OUTPUT (JSON only, no explanations):
{{
  "steps": [
    {{
      "id": "install-{ctx.target}",
      "phase": "install",
      "description": "Install {ctx.target} CLI tool",
      "command": "sudo {pkg_manager} install -y {ctx.target}",
      "expected_result": "{ctx.target} package installed successfully",
      "on_error": "stop",
      "dependencies": []
    }}
  ]
}}"""

    config_paths = [cf.get("path", "") for cf in config_files]
    config_contents = {cf.get("path", ""): cf.get("content", "") for cf in config_files}
    target_specific_rules = ""

    if ctx.target == "nginx":
        target_specific_rules = """
NGINX STEP RULES:
- The final HTTP validation step MUST require HTTP 200 on "/" on the configured HTTP port.
- Do NOT accept "any HTTP status", "any response", or 502/503 as success.
- Do NOT weaken validation just because a proxy/upstream is missing.
- If nginx is configured on an alternate port, validate exactly that port, but still require HTTP 200.
"""

    return f"""You are an installation step generator.

CONTEXT:
- Target software: {ctx.target}
- Deployment mode: {mode}
- Package manager: {pkg_manager}
- Working directory: {ctx.working_dir}
- Config files (will be written automatically): {json.dumps(config_paths)}

CONFIG FILE CONTENTS (read these to understand what ports/settings are configured):
{json.dumps(config_contents, indent=2)}

DISCOVERY DATA:
- Already installed: {json.dumps(already_installed)}
- Ports already in use: {json.dumps(ports_in_use)}
- Dependencies status: {json.dumps(dependencies)}
- Running containers: {json.dumps(running_containers)}
- Virtualization: {virtualization if virtualization else "none"}

TASK: Generate installation and configuration steps.

CRITICAL RULES:
- Do NOT install software that is already installed (check already_installed)
- Do NOT use ports that are already in use (check ports_in_use)
- If a container with same name exists, stop/remove it first
- Config files are written BEFORE steps execute - just reference them
- All commands must be idempotent where possible
- Use absolute paths
- Include proper error handling
- If Virtualization is "wsl": Do NOT use systemctl commands! WSL doesn't have systemd.
  Docker is already running via Docker Desktop. Just use docker/docker-compose directly.

PORT CONSISTENCY:
- READ the config file contents above carefully
- For validation steps, use the SAME ports that are configured (e.g., if you see "listen 80", use port 80)
- The docker-compose port mapping and validation commands MUST match the actual config

CONFIG FILE DEPLOYMENT:
- Config files are located in the working directory: {ctx.working_dir}
- For bare-metal mode:
  - Copy config files from working_dir to system config paths with sudo
  - Use the appropriate config directory for the target software
  - Test config syntax before reloading (if the software supports it)
  - Reload/restart the service to apply changes
  - IMPORTANT: Do NOT use a2enmod/a2dismod to change modules - work with existing modules
  - Examples:
    - Apache: sudo cp ... /etc/apache2/conf-available/ && sudo a2enconf ... && sudo systemctl reload apache2
    - nginx: sudo cp ... /etc/nginx/nginx.conf && sudo nginx -t && sudo systemctl reload nginx
    - MySQL: sudo cp ... /etc/mysql/conf.d/ && sudo systemctl restart mysql
- For docker/docker-compose mode:
  - Mount config files from working_dir into the container (already handled in docker-compose.yml)
  - Just start the container: "docker-compose -f {ctx.working_dir}/docker-compose.yml up -d"
  - For validation steps with docker exec, use the container_name from docker-compose.yml (should be "{ctx.target}")

STEP PHASES:
- install: Package installation (skip if already installed)
- configure: Copy config files to system paths (bare-metal) or start containers (docker)
- validate: Verify setup works
{target_specific_rules}

OUTPUT (JSON only, no explanations):
{{
  "steps": [
    {{
      "id": "<unique step id, e.g. install-nginx>",
      "phase": "install" | "configure" | "validate",
      "description": "<what this step does>",
      "command": "<shell command>",
      "expected_result": "<what indicates success>",
      "on_error": "continue" | "stop" | "retry",
      "dependencies": ["<step_id>", ...]
    }}
  ]
}}"""


# ---------------------------------------------------------------------------
# Phase 5: Validation Prompt
# ---------------------------------------------------------------------------

def build_validation_prompt(ctx: ConfigContext, steps: List[Dict[str, Any]], config_files: List[Dict[str, Any]], deployment: Dict[str, Any]) -> str:
    """Build prompt for Phase 5: Generate validation checks."""
    # CLI tools have no validation checks - benchmark validates by running the tool
    if is_cli_from_deployment(deployment):
        return f"""You are a validation check generator for CLI tools.

{ctx.target.upper()} IS A CLI TOOL - NOT A SERVICE!
CLI tools don't have ports, services, or running processes to check.
The benchmark will validate the tool by running it with the configured parameters.

OUTPUT (JSON only, no explanations):
{{
  "validation": {{
    "checks": []
  }}
}}"""

    # Get target ports from discovery
    target_ports = []
    if ctx.discovery and "target" in ctx.discovery:
        target_ports = ctx.discovery["target"].get("ports", [80, 443])

    mode = deployment.get("mode", "bare-metal")
    config_contents = {cf.get("path", ""): cf.get("content", "") for cf in config_files}
    target_specific_rules = ""

    if ctx.target == "nginx":
        target_specific_rules = """
NGINX VALIDATION RULES:
- The benchmark endpoint is HTTP GET "/" on the configured HTTP port.
- A valid nginx deployment MUST return HTTP 200 on "/".
- Do NOT accept 3xx/4xx/5xx codes as success.
- Do NOT treat 502 from a missing upstream as acceptable.
- If the config currently proxies "/" to an upstream, that is a misconfiguration for this benchmark and validation must fail.
"""

    return f"""You are a validation check generator.

CONTEXT:
- Target software: {ctx.target}
- Deployment mode: {mode}
- Default target ports: {json.dumps(target_ports)}
- Steps generated: {json.dumps([s.get("id") for s in steps])}

CONFIG FILE CONTENTS (read these to find the actual configured ports):
{json.dumps(config_contents, indent=2)}

TASK: Generate validation checks to verify the deployment succeeded.

PORT CONSISTENCY:
- READ the config files above to find what ports are actually configured
- Use ONLY those ports in validation commands
- Example: if you see "listen 80" in nginx.conf and "80:80" in docker-compose, use port 80

VALIDATION RULES:
- Validation commands must be SPECIFIC and MEANINGFUL
- The execution agent only checks exit codes
- For docker/docker-compose mode:
  - The container name should be "{ctx.target}" (as defined in docker-compose.yml)
  - BAD: "docker ps | grep nginx" - passes if ANY nginx exists
  - GOOD: "docker ps --filter name={ctx.target} --filter status=running -q | grep -q ."
  - Use "docker exec {ctx.target} ..." for validation inside container
- For web services: use curl to verify actual response on the correct port
- Include startup wait time if needed (sleep before curl)
{target_specific_rules}

OUTPUT (JSON only, no explanations):
{{
  "validation": {{
    "checks": [
      {{
        "name": "<check name>",
        "command": "<validation command>",
        "expected_output": "<regex or description>",
        "required": true | false
      }}
    ]
  }}
}}"""


# ---------------------------------------------------------------------------
# Phase 6: Rollback Prompt
# ---------------------------------------------------------------------------

def build_rollback_prompt(ctx: ConfigContext, steps: List[Dict[str, Any]], deployment: Dict[str, Any]) -> str:
    """Build prompt for Phase 6: Generate rollback procedures."""
    mode = deployment.get("mode", "bare-metal")

    # CLI tools don't need rollback - they have no state
    if is_cli_from_deployment(deployment):
        return f"""You are a rollback procedure generator for CLI tools.

{ctx.target.upper()} IS A CLI TOOL - NOT A SERVICE!
CLI tools have no state to rollback - they just execute and exit.

OUTPUT (JSON only, no explanations):
{{
  "rollback": {{
    "steps": []
  }}
}}"""

    return f"""You are a rollback procedure generator.

CONTEXT:
- Target software: {ctx.target}
- Deployment mode: {mode}
- Steps to rollback: {json.dumps([s.get("id") for s in steps])}

TASK: Generate rollback procedures to undo the deployment.

RULES:
- Steps should undo in reverse order
- For docker: stop and remove containers
- For bare-metal: stop service, remove package (optional)
- Be careful not to remove user data

OUTPUT (JSON only, no explanations):
{{
  "rollback": {{
    "steps": [
      {{
        "description": "<what this undoes>",
        "command": "<rollback command>"
      }}
    ]
  }}
}}"""


# ---------------------------------------------------------------------------
# Sector Runner with Retry Logic
# ---------------------------------------------------------------------------

def run_config_sector(
    sector_name: str,
    system_prompt: str,
    user_prompt: str = "Execute the task as instructed.",
    max_retries: int = 3,
    model: Optional[str] = None,
    temperature: float = 0.0,
) -> Dict[str, Any]:
    """Run a single configuration sector with retry logic."""
    last_error = None

    for attempt in range(max_retries):
        try:
            append_log(f"SECTOR_{sector_name.upper()}_PROMPT", system_prompt)

            res = run_agent(
                agent_name=f"configuration_{sector_name}",
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                model=model,
                temperature=temperature,
                log_to_file=True,
            )
            raw_text = res.get("text") or ""
            append_log(f"SECTOR_{sector_name.upper()}_OUTPUT", raw_text)

            cleaned = extract_json_block(raw_text)
            parsed = json.loads(cleaned)
            return parsed
        except json.JSONDecodeError as e:
            last_error = e
            print(f"[configuration] Sector '{sector_name}' attempt {attempt + 1} failed: JSON parse error", flush=True)
            continue
        except Exception as e:
            last_error = e
            print(f"[configuration] Sector '{sector_name}' attempt {attempt + 1} failed: {e}", flush=True)
            continue

    raise RuntimeError(f"Sector '{sector_name}' failed after {max_retries} attempts: {last_error}")


# ---------------------------------------------------------------------------
# Initial Configuration Generation (Modular)
# ---------------------------------------------------------------------------

def generate_configuration_initial(
    ctx: ConfigContext,
    model: Optional[str],
    temperature: float,
    reflect: bool,
    optimization_only: bool = False,
) -> Dict[str, Any]:
    """Generate initial configuration using modular LLM calls.

    Args:
        optimization_only: If True, skip phases 4-6 (steps, validation, rollback).
                          Used for optimization runs where only parameters are needed.
    """
    result: Dict[str, Any] = {}

    # Initialize meta
    run_id = str(uuid.uuid4())
    result["meta"] = {
        "run_id": run_id,
        "timestamp": utc_now_iso(),
        "target": ctx.target,
        "goal_profile": ctx.goal_profile,
        "mode": "initial",
    }

    print("[configuration] Phase 1: Determining deployment mode...", flush=True)
    # Phase 1: Deployment
    deployment_result = run_config_sector(
        "deployment",
        build_deployment_prompt(ctx),
        model=model,
        temperature=temperature,
    )
    result["deployment"] = deployment_result.get("deployment", {})

    # Preserve tool_type from planning (determined by planning agent)
    if ctx.plan and ctx.plan.get("deployment", {}).get("tool_type"):
        result["deployment"]["tool_type"] = ctx.plan["deployment"]["tool_type"]

    print("[configuration] Phase 2: Mapping parameters...", flush=True)
    # Phase 2: Parameters
    params_result = run_config_sector(
        "parameters",
        build_parameters_prompt(ctx, result["deployment"]),
        model=model,
        temperature=temperature,
    )
    result["parameters"] = params_result.get("parameters", [])

    print("[configuration] Phase 3: Generating config files...", flush=True)
    # Phase 3: Config Files
    files_result = run_config_sector(
        "config_files",
        build_config_files_prompt(ctx, result["deployment"], result["parameters"]),
        model=model,
        temperature=temperature,
    )
    result["config_files"] = files_result.get("config_files", [])

    # Phase 4-6: Steps, Validation, Rollback (skip in optimization-only mode)
    if not optimization_only:
        print("[configuration] Phase 4: Generating steps...", flush=True)
        # Phase 4: Steps
        steps_result = run_config_sector(
            "steps",
            build_steps_prompt(ctx, result["deployment"], result["config_files"]),
            model=model,
            temperature=temperature,
        )
        result["steps"] = steps_result.get("steps", [])
        if ctx.target == "nginx":
            discovery_ports = []
            if ctx.discovery and "target" in ctx.discovery:
                discovery_ports = ctx.discovery["target"].get("ports", [])
            result["steps"] = _enforce_nginx_steps(
                result["steps"],
                result["config_files"],
                discovery_ports,
            )

        print("[configuration] Phase 5: Generating validation checks...", flush=True)
        # Phase 5: Validation
        validation_result = run_config_sector(
            "validation",
            build_validation_prompt(ctx, result["steps"], result["config_files"], result["deployment"]),
            model=model,
            temperature=temperature,
        )
        result["validation"] = validation_result.get("validation", {})
        if ctx.target == "nginx":
            discovery_ports = []
            if ctx.discovery and "target" in ctx.discovery:
                discovery_ports = ctx.discovery["target"].get("ports", [])
            result["validation"] = _enforce_nginx_validation_checks(
                result["validation"],
                result["config_files"],
                discovery_ports,
            )

        print("[configuration] Phase 6: Generating rollback procedures...", flush=True)
        # Phase 6: Rollback
        rollback_result = run_config_sector(
            "rollback",
            build_rollback_prompt(ctx, result["steps"], result["deployment"]),
            model=model,
            temperature=temperature,
        )
        result["rollback"] = rollback_result.get("rollback", {})
    else:
        print("[configuration] Skipping phases 4-6 (optimization-only mode)", flush=True)
        result["steps"] = []
        result["validation"] = {}
        result["rollback"] = {}

    return result


# ---------------------------------------------------------------------------
# Recovery Configuration Generation
# ---------------------------------------------------------------------------

def build_recovery_prompt(
    ctx: ConfigContext,
    failed_step_id: str,
    error_message: str,
    previous_config: Dict[str, Any],
    successful_step_ids: List[str],
    retrieved_docs: Optional[List[str]] = None,
) -> str:
    """Build prompt for recovery mode."""
    prev_deployment_mode = previous_config.get("deployment", {}).get("mode", ctx.deployment_mode)
    target_specific_rules = ""

    failed_step = None
    if "steps" in previous_config:
        for step in previous_config["steps"]:
            if step.get("id") == failed_step_id:
                failed_step = step
                break

    # Build documentation section if available
    docs_section = ""
    if retrieved_docs:
        docs_section = "\n\nRELEVANT DOCUMENTATION (from RAG retrieval - USE THIS TO FIX THE ERROR):\n"
        for i, doc in enumerate(retrieved_docs[:5], 1):  # Limit to 5 docs
            # Truncate long docs
            doc_text = doc[:1500] + "..." if len(doc) > 1500 else doc
            docs_section += f"\n--- Document {i} ---\n{doc_text}\n"
        docs_section += "\nIMPORTANT: Use the documentation above to understand how to correctly configure this software.\n"

    if ctx.target == "nginx":
        target_specific_rules = """

NGINX RECOVERY RULES:
- The benchmarked endpoint is plain HTTP GET "/" and it MUST return HTTP 200.
- A recovery that only makes nginx listen but still returns 502/503/404 on "/" is NOT valid.
- Do NOT fix the problem by weakening validation or accepting 502 as success.
- Remove proxy_pass/fastcgi_pass/uwsgi_pass/scgi_pass/grpc_pass from the benchmarked "/" path unless a real backend is present and returns HTTP 200.
- Prefer a direct nginx-served response on "/" (for example static content from /usr/share/nginx/html).
"""

    return f"""You are a configuration recovery agent.

RECOVERY MODE: A configuration step has failed.

CONTEXT:
- Target: {ctx.target}
- Deployment mode: {prev_deployment_mode} (DO NOT CHANGE)
- Working directory: {ctx.working_dir}
- Failed step ID: {failed_step_id}
- Error message: {error_message}

FAILED STEP:
{json.dumps(failed_step, indent=2) if failed_step else "Not found"}

SUCCESSFUL STEPS (DO NOT MODIFY):
{json.dumps(successful_step_ids)}

PREVIOUS CONFIGURATION:
{json.dumps(previous_config, indent=2)}

DISCOVERY DATA:
{json.dumps(ctx.discovery, indent=2) if ctx.discovery else "{}"}
{docs_section}
TASK: Fix the failed step and regenerate the configuration.

CRITICAL RULES:
1. Keep ALL successful steps EXACTLY unchanged
2. Fix the failed step (keep the same step ID)
3. Adjust steps that come AFTER the failed step if needed
4. Keep the same deployment mode

ERROR PATTERN ANALYSIS - CRITICAL:
When you see an error like "directive X is not allowed here" or "syntax error":
- The error shows only the FIRST problem, there may be MORE similar issues
- Analyze the ENTIRE config file for the same type of mistake
- Fix ALL occurrences of the pattern, not just the one mentioned
- Example: if "worker_connections" is misplaced, check if OTHER directives are also misplaced
- Review the config file structure holistically and fix ALL structural issues at once

CONFIG FILE FIXES:
If the error is in a config file (like nginx.conf, my.cnf, apache2.conf, etc.):
- The error message tells you what's wrong and where
- CRITICAL: Use the CORRECT NATIVE syntax for {ctx.target}:

  Apache httpd (apache2.conf/httpd.conf):
  - Directives: ServerRoot, Listen, ServerName, DocumentRoot, ErrorLog
  - Blocks: <VirtualHost>, <Directory>, <Location>, <IfModule>
  - NO semicolons at end of lines
  - NO nginx syntax like worker_processes, events {{}}, http {{}}, server {{}}, location {{}}
  - Include directive: "Include /path" (no semicolon)
  - TypesConfig for mime types: "TypesConfig /etc/mime.types"

  nginx (nginx.conf):
  - Requires events {{}}, http {{}}, server {{}} blocks
  - Uses semicolons: "worker_processes 4;"
  - Uses location {{}} for URL routing

  MySQL/MariaDB: [sections] with key=value
  PostgreSQL: key = value format

- Regenerate the ENTIRE config file with correct structure
- Don't just move one line - ensure ALL directives are in their correct context/block
- If you used nginx syntax for Apache, you must COMPLETELY rewrite the config in Apache format

DOCKER CONFIG ERRORS:
If the container keeps restarting or shows config errors:
- Your config file is likely incomplete or has wrong paths
- Compare your config against any DEFAULT CONFIG REFERENCE provided earlier
- Ensure ALL essential directives from the reference are present
- Do NOT generate a minimal config - use the reference as your base
- Add your performance parameters to the complete base config

CONNECTION REFUSED / PORT ERRORS:
If you see "Connection refused" or "Failed to connect to port X":
- CRITICAL: Check if the port in the failed command matches the ACTUAL configured port
- Compare: docker-compose.yml ports, config file listen/bind port, and validation commands
- They MUST ALL match! If config says "listen 80" and docker maps "80:80", validation must use port 80
- Fix the validation command to use the correct port that matches the configuration
- Also check if the service is actually starting (look for startup errors in container logs)

CONSISTENCY CHECK:
Before returning the configuration, verify ALL of these match:
- The port in config_files (e.g., "listen 80" in nginx.conf)
- The port mapping in docker-compose.yml (e.g., "80:80")
- The port in validation/steps commands (e.g., "curl http://localhost:80")

ABSOLUTELY NO PLACEHOLDER TEXT:
- The "content" field in config_files MUST contain the FULL, ACTUAL, VALID file content
- Do NOT use phrases like "<content ... as shown above>", "<corrected content>", or similar
- Do NOT reference other sections with "as shown above" or "as described earlier"
- Every config file must be COMPLETE and ready to be written directly to disk
- If you need to fix a config file, write out the ENTIRE corrected content
{target_specific_rules}

OUTPUT: Return the COMPLETE updated configuration JSON with all sections:
- meta, deployment, steps, config_files, parameters, validation, rollback"""


def generate_configuration_recovery(
    ctx: ConfigContext,
    failed_step_id: str,
    error_message: str,
    previous_config: Dict[str, Any],
    model: Optional[str],
    temperature: float,
    successful_step_ids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Generate recovery configuration after a failed step.

    Now includes RAG-based error analysis: retrieves relevant documentation
    from the database to help fix the error intelligently.
    """
    if successful_step_ids is None:
        successful_step_ids = []

    # Step 1: Retrieve relevant documentation based on the error
    print(f"[configuration] Analyzing error and retrieving documentation...", flush=True)
    retrieved_docs = retrieve_error_documentation(
        target=ctx.target,
        error_message=error_message,
        n_results=5,
    )
    append_log("RETRIEVED_ERROR_DOCS", {
        "target": ctx.target,
        "error_snippet": error_message[:500],
        "num_docs_retrieved": len(retrieved_docs),
    })

    # Step 2: Build recovery prompt with retrieved documentation
    system_prompt = build_recovery_prompt(
        ctx, failed_step_id, error_message, previous_config, successful_step_ids,
        retrieved_docs=retrieved_docs,
    )

    append_log("RECOVERY_PROMPT", system_prompt)

    print(f"[configuration] Generating recovery for failed step: {failed_step_id}", flush=True)

    result = run_agent(
        agent_name="configuration_recovery",
        system_prompt=system_prompt,
        user_prompt="Generate the fixed configuration.",
        model=model,
        temperature=temperature,
        reflect=False,
    )

    raw_text = result.get("text", "")
    append_log("RECOVERY_OUTPUT", raw_text)

    cleaned = extract_json_block(raw_text)

    try:
        config = json.loads(cleaned)
    except Exception as e:
        print(f"[configuration] Error parsing recovery JSON: {e}", flush=True)
        return previous_config

    # Ensure successful steps are preserved
    if isinstance(config, dict) and successful_step_ids and "steps" in previous_config:
        config = _preserve_successful_steps(config, previous_config, successful_step_ids)

    # Add metadata
    if isinstance(config, dict):
        config.setdefault("meta", {})
        config["meta"]["run_id"] = str(result.get("run_id", uuid.uuid4()))
        config["meta"]["timestamp"] = utc_now_iso()
        config["meta"]["target"] = ctx.target
        config["meta"]["goal_profile"] = ctx.goal_profile
        config["meta"]["mode"] = "recovery"
        config["meta"]["recovered_from_step"] = failed_step_id
        config["meta"]["preserved_steps"] = successful_step_ids
        if ctx.target == "nginx":
            discovery_ports = []
            if ctx.discovery and "target" in ctx.discovery:
                discovery_ports = ctx.discovery["target"].get("ports", [])
            config["steps"] = _enforce_nginx_steps(
                config.get("steps", []),
                config.get("config_files", []),
                discovery_ports,
            )
            config["validation"] = _enforce_nginx_validation_checks(
                config.get("validation", {}),
                config.get("config_files", []),
                discovery_ports,
            )

    return config


def _preserve_successful_steps(
    new_config: Dict[str, Any],
    previous_config: Dict[str, Any],
    successful_step_ids: List[str],
) -> Dict[str, Any]:
    """Ensure successful steps from previous config are preserved exactly."""
    if "steps" not in new_config:
        return new_config

    original_steps = {
        step["id"]: step
        for step in previous_config.get("steps", [])
        if step.get("id") in successful_step_ids
    }

    new_steps = []
    for step in new_config["steps"]:
        step_id = step.get("id")
        if step_id in original_steps:
            new_steps.append(original_steps[step_id])
        else:
            new_steps.append(step)

    existing_ids = {s.get("id") for s in new_steps}
    for step_id in successful_step_ids:
        if step_id not in existing_ids and step_id in original_steps:
            original_order = [s.get("id") for s in previous_config.get("steps", [])]
            insert_idx = 0
            for i, new_step in enumerate(new_steps):
                new_id = new_step.get("id")
                if new_id in original_order:
                    if original_order.index(step_id) > original_order.index(new_id):
                        insert_idx = i + 1
            new_steps.insert(insert_idx, original_steps[step_id])

    new_config["steps"] = new_steps
    return new_config


def validate_configuration(config: Dict[str, Any]) -> List[str]:
    """Validate configuration structure."""
    errors = []

    required_keys = ["meta", "deployment", "steps"]
    for key in required_keys:
        if key not in config:
            errors.append(f"Missing required key: {key}")

    if "steps" in config:
        if not isinstance(config["steps"], list):
            errors.append("'steps' must be a list")
        else:
            step_ids = set()
            for i, step in enumerate(config["steps"]):
                if not isinstance(step, dict):
                    errors.append(f"Step {i} is not a dictionary")
                    continue

                if "id" not in step:
                    errors.append(f"Step {i} missing 'id'")
                else:
                    step_id = step["id"]
                    if step_id in step_ids:
                        errors.append(f"Duplicate step ID: {step_id}")
                    step_ids.add(step_id)

                if "command" not in step:
                    errors.append(f"Step {step.get('id', i)} missing 'command'")

    if config.get("meta", {}).get("target") == "nginx":
        errors.extend(_validate_nginx_configuration(config))

    return errors


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------

def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Configuration agent that generates installation and configuration commands."
    )
    parser.add_argument("--model", default=None, help="LLM model to use")
    parser.add_argument("--temperature", type=float, default=0.0, help="LLM temperature")
    parser.add_argument("--reflect", action="store_true", help="Enable reflection mode")

    # Recovery mode arguments
    parser.add_argument("--recovery-mode", action="store_true", help="Run in recovery mode")
    parser.add_argument("--failed-step", default=None, help="ID of failed step (recovery)")
    parser.add_argument("--error-message", default=None, help="Error message (recovery)")
    parser.add_argument("--previous-config", default=None, help="Path to previous config (recovery)")
    parser.add_argument("--successful-steps", default=None, help="Comma-separated successful step IDs")

    # Optimization mode (skip steps, validation, rollback)
    parser.add_argument(
        "--optimization-only",
        action="store_true",
        help="Skip steps, validation, rollback phases (for optimization runs)"
    )

    args = parser.parse_args()

    ensure_dirs()

    print(f"[configuration] Starting modular configuration agent...", flush=True)
    print(f"[configuration] Output directory: {OUT_DIR}", flush=True)

    # Define working directory
    working_dir = os.path.abspath(os.path.join(OUT_DIR, "deploy"))
    os.makedirs(working_dir, exist_ok=True)
    print(f"[configuration] Working directory: {working_dir}", flush=True)

    # Build context
    ctx = build_context(working_dir)

    append_log("CONTEXT", {
        "target": ctx.target,
        "goal_profile": ctx.goal_profile,
        "deployment_mode": ctx.deployment_mode,
        "package_manager": ctx.package_manager,
        "os_id": ctx.os_id,
        "os_like": ctx.os_like,
        "working_dir": working_dir,
    })

    # Generate configuration based on mode
    if args.recovery_mode:
        if not args.failed_step or not args.error_message:
            print("[configuration] ERROR: Recovery mode requires --failed-step and --error-message", flush=True)
            return

        previous_config = {}
        if args.previous_config and os.path.exists(args.previous_config):
            previous_config = safe_load_json(args.previous_config, "previous configuration") or {}
        elif os.path.exists(CONFIG_OUTPUT):
            previous_config = safe_load_json(CONFIG_OUTPUT, "previous configuration") or {}

        if not previous_config:
            print("[configuration] ERROR: Cannot find previous configuration for recovery", flush=True)
            return

        successful_step_ids = []
        if args.successful_steps:
            successful_step_ids = [s.strip() for s in args.successful_steps.split(",") if s.strip()]

        config = generate_configuration_recovery(
            ctx=ctx,
            failed_step_id=args.failed_step,
            error_message=args.error_message,
            previous_config=previous_config,
            model=args.model,
            temperature=args.temperature,
            successful_step_ids=successful_step_ids,
        )
    else:
        # Initial mode (default)
        config = generate_configuration_initial(
            ctx=ctx,
            model=args.model,
            temperature=args.temperature,
            reflect=args.reflect,
            optimization_only=args.optimization_only,
        )

    # Validate
    validation_errors = validate_configuration(config)
    if validation_errors:
        print(f"[configuration] Validation warnings: {len(validation_errors)}", flush=True)
        for error in validation_errors:
            print(f"  - {error}", flush=True)
        config.setdefault("_validation_errors", []).extend(validation_errors)

    # Save
    write_json(CONFIG_OUTPUT, config)
    append_log("FINAL_CONFIGURATION", config)

    print(f"[configuration] Configuration saved to: {CONFIG_OUTPUT}", flush=True)

    if "steps" in config:
        print(f"[configuration] Generated {len(config['steps'])} steps", flush=True)
    if "config_files" in config:
        print(f"[configuration] Generated {len(config['config_files'])} config files", flush=True)

    print("[configuration] Done!", flush=True)


if __name__ == "__main__":
    main()
