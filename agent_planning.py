#!/usr/bin/env python3
"""
Planning Agent (Modular)
========================

This agent creates configuration plans based on discovery data and optional
performance models. Uses modular prompts for deterministic generation.

Architecture:
1. Load discovery data and optional performance model
2. Generate plan in 6 sequential phases:
   - Phase 1: Deployment (docker vs bare-metal)
   - Phase 2: Sizing (CPU, memory, network, storage)
   - Phase 3: Parameters (critical + recommended)
   - Phase 4: Security (user, caps, TLS)
   - Phase 5: Observability (logs, metrics)
   - Phase 6: Analysis (risks, unknowns, next steps)
3. Generate search queries based on the plan
"""

import os
import json
import uuid
import argparse
from datetime import datetime, timezone
from typing import Any, Dict, Optional

try:
    from ma_openai.wrapper import run_agent
except Exception:
    from wrapper import run_agent  # type: ignore

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

OUT_DIR = os.environ.get("MA_OUT_DIR", "out")
LOG_DIR = os.environ.get("MA_LOG_DIR", "logs")
PLAN_PATH = os.path.join(OUT_DIR, "agent_planning_plan.json")
QUERY_PATH = os.path.join(OUT_DIR, "agent_planning_query.json")
PLANNING_LOG = os.path.join(LOG_DIR, "planning.log")

# ---------------------------------------------------------------------------
# CLI Tool Detection
# ---------------------------------------------------------------------------
# The agent determines if a target is a CLI tool or service during deployment.
# No hardcoded list - the agent decides based on the software's nature.


def is_cli_tool_from_deployment(deployment: dict) -> bool:
    """Check if deployment indicates this is a CLI tool."""
    return deployment.get("tool_type") == "cli"


# Legacy function for backwards compatibility - checks deployment dict
def is_cli_tool(target: str, deployment: dict = None) -> bool:
    """Check if target is a CLI tool. Prefers deployment decision if available."""
    if deployment:
        return is_cli_tool_from_deployment(deployment)
    # Fallback: return False (assume service) if no deployment info
    return False


def get_cli_tool_params(target: str) -> dict:
    """Placeholder - agent determines params via knowledge or --help."""
    return {}


def build_cli_tool_guidance(target: str) -> str:
    """Build generic guidance for CLI tools."""
    return f"""
CLI TOOL GUIDANCE FOR {target.upper()}
======================================
If {target} is a CLI tool (not a service/daemon):

KEY DIFFERENCES FROM SERVICES:
- Runs once per invocation, then exits (not a persistent daemon)
- Configuration via command-line flags, NOT config files
- No network ports or sockets
- No memory caches or worker pools
- No systemctl/service restart needed

HOW TO DETERMINE PARAMETERS:
1. Use your knowledge of {target}'s command-line interface
2. Common CLI tool parameters include:
   - threads/jobs (-t, -j, --threads): Parallel processing threads
   - compression level (-1 to -9, --level, --preset): Speed vs quality/size
   - quality settings (--crf, --quality): Output quality control
   - algorithm/method selection (--method, -m): Compression algorithm

GOAL-BASED PARAMETER SELECTION:
- high-performance: Maximize speed (more threads, faster presets)
- quality: Maximize output quality (slower presets, better settings)
- balanced: Reasonable tradeoff between speed and quality

OUTPUT FORMAT:
Use command-line flag format: "--threads 12", "--preset veryslow", "-9", etc.
"""


# ---------------------------------------------------------------------------
# Utility Functions
# ---------------------------------------------------------------------------

def ensure_dirs() -> None:
    """Create output directories if they don't exist."""
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)


def read_json(path: str) -> dict:
    """Read JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str, data: dict) -> None:
    """Write JSON file."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def append_log(header: str, payload: object) -> None:
    """Append to planning log file."""
    os.makedirs(os.path.dirname(PLANNING_LOG), exist_ok=True)
    with open(PLANNING_LOG, "a", encoding="utf-8") as f:
        f.write(f"\n=== {header} ===\n")
        if isinstance(payload, str):
            f.write(payload + "\n")
        else:
            f.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def utc_now_iso() -> str:
    """Get current UTC timestamp in ISO format."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def extract_json_block(text: str) -> str:
    """Extract JSON from text that may contain markdown fences."""
    t = text.strip()
    if t.startswith("```"):
        lines = t.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        t = "\n".join(lines).strip()
    first = t.find("{")
    last = t.rfind("}")
    if first != -1 and last != -1 and last > first:
        t = t[first:last + 1]
    return t.strip()


def safe_load_discovery() -> dict:
    """Load discovery data from expected locations."""
    candidate = os.path.join(OUT_DIR, "agent_discovery_audit.json")
    if os.path.exists(candidate):
        return read_json(candidate)

    fallback = "/mnt/data/agent_discovery_audit.json"
    if os.path.exists(fallback):
        return read_json(fallback)

    raise FileNotFoundError(
        f"No agent_discovery_audit.json found. Expected at '{candidate}' or '{fallback}'. "
        "Run the discovery agent first with the same MA_OUT_DIR."
    )


def read_performance_model(path: str | None) -> dict:
    """Load performance model if available."""
    if path and os.path.exists(path):
        return read_json(path)
    return {}


# ---------------------------------------------------------------------------
# Sector Runner with Retry Logic
# ---------------------------------------------------------------------------

def run_planning_sector(
    sector_name: str,
    system_prompt: str,
    user_prompt: str = "Execute the task as instructed.",
    max_retries: int = 3,
    model: Optional[str] = None,
    temperature: float = 0.0,
) -> Dict[str, Any]:
    """Run a single planning sector with retry logic."""
    last_error = None

    for attempt in range(max_retries):
        try:
            append_log(f"SECTOR_{sector_name.upper()}_PROMPT", system_prompt)

            res = run_agent(
                agent_name=f"planning_{sector_name}",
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
            print(f"[planning] Sector '{sector_name}' attempt {attempt + 1} failed: JSON parse error", flush=True)
            continue
        except Exception as e:
            last_error = e
            print(f"[planning] Sector '{sector_name}' attempt {attempt + 1} failed: {e}", flush=True)
            continue

    raise RuntimeError(f"Sector '{sector_name}' failed after {max_retries} attempts: {last_error}")


# ---------------------------------------------------------------------------
# Phase 1: Deployment Prompt
# ---------------------------------------------------------------------------

def build_deployment_prompt(
    discovery: Dict[str, Any],
    target: str,
    goal_profile: str,
) -> str:
    """Build prompt for Phase 1: Deployment decision."""
    return f"""You are a Linux systems planner.

CONTEXT:
- Target software: {target}
- Goal profile: {goal_profile}

DISCOVERY DATA (full system information):
{json.dumps(discovery, indent=2)}

TASK: Decide the deployment mode AND tool type for {target}.

STEP 1 - DETERMINE TOOL TYPE:
First, decide if {target} is a CLI tool or a service:

CLI TOOLS are:
- Invoked on-demand, run once, then exit (e.g., encoders, compressors, converters)
- Examples: x264, ffmpeg, 7z, gzip, lrzip, imagemagick, gcc, make
- Configured via command-line flags, NOT config files
- Do NOT listen on network ports
- Do NOT run as daemons/services

SERVICES are:
- Long-running daemons that stay running continuously
- Examples: nginx, apache, mysql, postgresql, redis, mongodb
- Configured via config files (nginx.conf, my.cnf, etc.)
- Usually listen on network ports
- Managed via systemctl or run as containers

STEP 2 - CHOOSE DEPLOYMENT MODE:
- CLI tools: ALWAYS use bare-metal (containers add unnecessary overhead)
- Services: STRONGLY prefer docker-compose if Docker is available
  - Docker avoids conflicts with system packages
  - Docker allows clean, reproducible configuration
  - Only use bare-metal if Docker is unavailable

OUTPUT (JSON only, no explanations):
{{
  "deployment": {{
    "tool_type": "cli" | "service",
    "mode": "docker" | "docker-compose" | "bare-metal",
    "rationale": "<brief explanation>",
    "prerequisites": ["<packages or tools needed>"]
  }}
}}"""


# ---------------------------------------------------------------------------
# Phase 2: Sizing Prompt
# ---------------------------------------------------------------------------

def build_sizing_prompt(
    discovery: Dict[str, Any],
    target: str,
    goal_profile: str,
    deployment: Dict[str, Any],
) -> str:
    """Build prompt for Phase 2: Resource sizing."""
    # Check tool_type from deployment decision
    is_cli = deployment.get("tool_type") == "cli"

    if is_cli:
        cli_guidance = f"""
IMPORTANT: {target} is a CLI TOOL (as determined in deployment phase).
CLI tools do NOT have:
- Worker processes (they run once per invocation)
- Memory caches (they use memory during execution only)
- Network ports or sockets
- Log directories or files

For CLI tools, output MINIMAL sizing - only threads matter:
{{
  "sizing": {{
    "cpu": {{
      "threads": <number of CPU cores to use>
    }}
  }}
}}
"""
        output_schema = """
OUTPUT (JSON only, no explanations):
{
  "sizing": {
    "cpu": {
      "threads": <number based on logical_cpus>
    }
  }
}"""
    else:
        cli_guidance = """
SIZING RULES FOR SERVICES:
- workers: typically 1-2x logical CPUs for CPU-bound, more for I/O-bound
- cache_mb: based on available memory, leave room for OS
- ports: avoid ports already in use (check discovery data)
- backlog: higher for high-traffic scenarios
- Choose filesystem and mount options based on disk type
"""
        output_schema = """
OUTPUT (JSON only, no explanations):
{{
  "sizing": {{
    "cpu": {{
      "workers": "auto" | <number>,
      "affinity": "<optional CPU affinity>"
    }},
    "memory": {{
      "cache_mb": <number>,
      "limits": "<optional memory limit>"
    }},
    "network": {{
      "ports": [<port numbers>],
      "backlog": <number>,
      "keepalive": <number>
    }},
    "storage": {{
      "fs": "ext4" | "xfs" | "...",
      "mount_opts": ["noatime", "..."],
      "logs_path": "/var/log/..."
    }}
  }}
}}"""

    return f"""You are a Linux systems planner.

CONTEXT:
- Target software: {target}
- Goal profile: {goal_profile}
- Deployment decision: {json.dumps(deployment)}

DISCOVERY DATA (full system information):
{json.dumps(discovery, indent=2)}

TASK: Determine optimal resource sizing for {target}.
{cli_guidance}
{output_schema}"""


# ---------------------------------------------------------------------------
# Phase 3: Parameters Prompt
# ---------------------------------------------------------------------------

def build_parameters_prompt(
    discovery: Dict[str, Any],
    target: str,
    goal_profile: str,
    performance_model: Dict[str, Any],
    sizing: Dict[str, Any],
    deployment: Dict[str, Any] = None,
    max_parameters: int = None,
) -> str:
    """Build prompt for Phase 3: Configuration parameters."""
    # Check tool_type from deployment decision
    is_cli = deployment.get("tool_type") == "cli" if deployment else False

    # Build CLI tool guidance if applicable
    cli_guidance = build_cli_tool_guidance(target) if is_cli else ""

    # Build performance model context
    perf_model_context = ""
    if performance_model:
        perf_model_context = f"""
PERFORMANCE MODEL AVAILABLE:
{json.dumps(performance_model, indent=2)}

PERFORMANCE MODEL USAGE:
- Parameters have 'importance' scores (0.0 to 1.0)
- importance > 0.1: Significant impact, strongly consider
- importance 0.01-0.1: Moderate impact, include if relevant
- importance < 0.01: Minimal impact, usually skip

ONE-HOT ENCODED PARAMETERS:
- If parameter has 'parent_parameter' and 'represents_value', it's one-hot encoded
- Example: {{"name": "level_8", "parent_parameter": "level", "represents_value": 8}}
- Group by parent_parameter, choose value with highest importance
- Output the PARENT parameter with chosen VALUE, not the binary toggle

BOOLEAN PARAMETERS:
- type='bool' with possible_values [0, 1]
- 0 = disabled, 1 = enabled

NUMERIC PARAMETERS:
- May have 'values': specific allowed values
- May have 'min', 'max': valid range
"""
    elif is_cli:
        # If it's a CLI tool without performance model, use the CLI tool guidance
        perf_model_context = f"""
NO PERFORMANCE MODEL - use your knowledge of {target}'s command-line parameters.
{cli_guidance}
"""
    else:
        perf_model_context = """
NO PERFORMANCE MODEL - use general best practices for the target software.
"""

    # Different rules for CLI tools vs services
    if is_cli:
        rules_section = f"""
RULES FOR CLI TOOLS:
- Use your knowledge of {target}'s command-line interface
- Do NOT invent service parameters like "network.backlog" or "memory.cache_mb"
- For {goal_profile} goal:
  - high-performance: optimize for speed (e.g., more threads, faster presets)
  - low-latency: minimize processing time (e.g., faster presets, fewer features)
  - quality: optimize output quality (e.g., slower presets, more reference frames)
  - balanced: reasonable tradeoff between speed and quality
- threads: typically set to number of CPU cores for parallel processing
"""
    else:
        rules_section = """
RULES:
- Critical parameters: Essential for the goal_profile, high impact
- Recommended parameters: Useful optimizations, moderate impact
- Include concrete proposed values based on system resources
- Preserve parameter names from performance_model for downstream mapping
"""

    return f"""You are a Linux systems planner.

CONTEXT:
- Target software: {target}
- Goal profile: {goal_profile}
- Sizing decisions: {json.dumps(sizing)}

DISCOVERY DATA (full system information):
{json.dumps(discovery, indent=2)}
{perf_model_context}

TASK: Determine critical and recommended configuration parameters.
{f"PARAMETER LIMIT: Select at most {max_parameters} total parameters (critical + recommended combined). Only include parameters with meaningful impact - do not pad to reach this limit." if max_parameters else ""}
{rules_section}
OUTPUT (JSON only, no explanations):
{{
  "parameters": {{
    "critical": [
      {{
        "name": "<parameter name>",
        "proposed": <value>,
        "reason": "<why this value>"
      }}
    ],
    "recommended": [
      {{
        "name": "<parameter name>",
        "proposed": <value>,
        "reason": "<why this value>"
      }}
    ]
  }}
}}"""


# ---------------------------------------------------------------------------
# Phase 4: Security Prompt
# ---------------------------------------------------------------------------

def build_security_prompt(
    discovery: Dict[str, Any],
    target: str,
    goal_profile: str,
    deployment: Dict[str, Any],
) -> str:
    """Build prompt for Phase 4: Security basics."""
    return f"""You are a Linux systems planner focusing on security.

CONTEXT:
- Target software: {target}
- Goal profile: {goal_profile}
- Deployment decision: {json.dumps(deployment)}

DISCOVERY DATA (full system information):
{json.dumps(discovery, indent=2)}

TASK: Define security basics for {target}.

SECURITY CONSIDERATIONS:
- Run as non-root user where possible
- Minimal Linux capabilities
- TLS configuration (enable if applicable)
- HTTP/2 support if web-facing

OUTPUT (JSON only, no explanations):
{{
  "security_basics": {{
    "user": "<username to run as>",
    "caps": ["<linux capabilities if needed>"],
    "tls": {{
      "enable": true | false,
      "http2": true | false
    }}
  }}
}}"""


# ---------------------------------------------------------------------------
# Phase 5: Observability Prompt
# ---------------------------------------------------------------------------

def build_observability_prompt(
    discovery: Dict[str, Any],
    target: str,
    goal_profile: str,
    sizing: Dict[str, Any],
) -> str:
    """Build prompt for Phase 5: Observability configuration."""
    return f"""You are a Linux systems planner focusing on observability.

CONTEXT:
- Target software: {target}
- Goal profile: {goal_profile}
- Sizing decisions: {json.dumps(sizing)}

DISCOVERY DATA (full system information):
{json.dumps(discovery, indent=2)}

TASK: Define observability configuration for {target}.

OBSERVABILITY CONSIDERATIONS:
- Access logs: path and format
- Error log level: info for production, debug for troubleshooting
- Metrics exposure: consider if Prometheus/metrics endpoint is needed

OUTPUT (JSON only, no explanations):
{{
  "observability": {{
    "logs": {{
      "access_log": "<path to access log>",
      "error_log": "<path to error log>",
      "level": "info" | "warn" | "error" | "debug"
    }},
    "metrics": {{
      "expose": true | false,
      "endpoint": "<metrics endpoint if exposed>"
    }}
  }}
}}"""


# ---------------------------------------------------------------------------
# Phase 6: Analysis Prompt
# ---------------------------------------------------------------------------

def build_analysis_prompt(
    discovery: Dict[str, Any],
    target: str,
    goal_profile: str,
    deployment: Dict[str, Any],
    sizing: Dict[str, Any],
    parameters: Dict[str, Any],
) -> str:
    """Build prompt for Phase 6: Risks, unknowns, and next steps."""
    return f"""You are a Linux systems planner performing risk analysis.

CONTEXT:
- Target software: {target}
- Goal profile: {goal_profile}
- Deployment: {json.dumps(deployment)}
- Sizing: {json.dumps(sizing)}
- Parameters: {json.dumps(parameters)}

DISCOVERY DATA (full system information):
{json.dumps(discovery, indent=2)}

TASK: Identify risks, unknowns, and next steps.

ANALYSIS CRITERIA:
- Unknowns: Things that need clarification or testing
- Risks: Potential issues with the planned configuration
- Next steps: Actions to take after initial deployment

OUTPUT (JSON only, no explanations):
{{
  "environment_use": {{
    "virtualization": "<detected virtualization>",
    "containers": ["<active container runtimes>"],
    "cgroups": {{
      "cpu_quota": "unlimited" | <number>,
      "memory_limit_bytes": "unlimited" | <number>
    }}
  }},
  "unknowns": ["<things that need clarification>"],
  "risks": ["<potential issues>"],
  "next_steps": ["<recommended actions>"]
}}"""


# ---------------------------------------------------------------------------
# Phase 7: Search Queries Prompt
# ---------------------------------------------------------------------------

def build_queries_prompt(
    discovery: Dict[str, Any],
    target: str,
    goal_profile: str,
    plan: Dict[str, Any],
    performance_model: Dict[str, Any],
) -> str:
    """Build prompt for Phase 7: Search query generation."""
    perf_model_hint = ""
    if performance_model:
        perf_model_hint = f"""
PERFORMANCE MODEL:
{json.dumps(performance_model, indent=2)}

PERFORMANCE MODEL USAGE:
- Generate queries for parameters YOU selected in the plan
- For one-hot encoded parameters (with parent_parameter), query the PARENT name
- Include specific values from metadata for targeted queries
"""

    return f"""You are a Linux systems planner generating search queries.

CONTEXT:
- Target software: {target}
- Goal profile: {goal_profile}

DISCOVERY DATA:
{json.dumps(discovery, indent=2)}

GENERATED PLAN:
{json.dumps(plan, indent=2)}
{perf_model_hint}

TASK: Generate focused search queries for documentation retrieval.

QUERY GUIDELINES:
- Target official documentation and practical tuning guides
- Include version hints where relevant
- Use tags to categorize queries
- must_have: Required terms in results
- nice_to_have: Preferred but optional terms

OUTPUT (JSON only, no explanations):
{{
  "queries": [
    {{
      "q": "<search query>",
      "tags": ["<category tags>"],
      "must_have": ["<required terms>"],
      "nice_to_have": ["<optional terms>"]
    }}
  ]
}}"""


# ---------------------------------------------------------------------------
# Plan Generation (Modular)
# ---------------------------------------------------------------------------

def generate_plan(
    discovery: Dict[str, Any],
    target: str,
    goal_profile: str,
    performance_model: Dict[str, Any],
    model: Optional[str],
    temperature: float,
    max_parameters: int = None,
) -> Dict[str, Any]:
    """Generate configuration plan using modular LLM calls."""
    result: Dict[str, Any] = {}

    # Initialize meta
    run_id = str(uuid.uuid4())
    result["meta"] = {
        "target": target,
        "goal_profile": goal_profile,
        "timestamp": utc_now_iso(),
        "source_run_id": run_id,
    }

    print("[planning] Phase 1: Determining deployment mode...", flush=True)
    # Phase 1: Deployment
    deployment_result = run_planning_sector(
        "deployment",
        build_deployment_prompt(discovery, target, goal_profile),
        model=model,
        temperature=temperature,
    )
    result["deployment"] = deployment_result.get("deployment", {})

    print("[planning] Phase 2: Determining resource sizing...", flush=True)
    # Phase 2: Sizing
    sizing_result = run_planning_sector(
        "sizing",
        build_sizing_prompt(discovery, target, goal_profile, result["deployment"]),
        model=model,
        temperature=temperature,
    )
    result["sizing"] = sizing_result.get("sizing", {})

    print("[planning] Phase 3: Selecting parameters...", flush=True)
    # Phase 3: Parameters
    params_result = run_planning_sector(
        "parameters",
        build_parameters_prompt(discovery, target, goal_profile, performance_model, result["sizing"], result["deployment"], max_parameters=max_parameters),
        model=model,
        temperature=temperature,
    )
    result["parameters"] = params_result.get("parameters", {})

    print("[planning] Phase 4: Configuring security...", flush=True)
    # Phase 4: Security
    security_result = run_planning_sector(
        "security",
        build_security_prompt(discovery, target, goal_profile, result["deployment"]),
        model=model,
        temperature=temperature,
    )
    result["security_basics"] = security_result.get("security_basics", {})

    print("[planning] Phase 5: Setting up observability...", flush=True)
    # Phase 5: Observability
    obs_result = run_planning_sector(
        "observability",
        build_observability_prompt(discovery, target, goal_profile, result["sizing"]),
        model=model,
        temperature=temperature,
    )
    result["observability"] = obs_result.get("observability", {})

    print("[planning] Phase 6: Analyzing risks and unknowns...", flush=True)
    # Phase 6: Analysis
    analysis_result = run_planning_sector(
        "analysis",
        build_analysis_prompt(
            discovery, target, goal_profile,
            result["deployment"], result["sizing"], result["parameters"]
        ),
        model=model,
        temperature=temperature,
    )
    result["environment_use"] = analysis_result.get("environment_use", {})
    result["unknowns"] = analysis_result.get("unknowns", [])
    result["risks"] = analysis_result.get("risks", [])
    result["next_steps"] = analysis_result.get("next_steps", [])

    return result


def generate_queries(
    discovery: Dict[str, Any],
    target: str,
    goal_profile: str,
    plan: Dict[str, Any],
    performance_model: Dict[str, Any],
    model: Optional[str],
    temperature: float,
) -> Dict[str, Any]:
    """Generate search queries based on the plan."""
    print("[planning] Phase 7: Generating search queries...", flush=True)

    queries_result = run_planning_sector(
        "queries",
        build_queries_prompt(discovery, target, goal_profile, plan, performance_model),
        model=model,
        temperature=temperature,
    )

    # Build result with meta
    result = {
        "meta": {
            "target": target,
            "goal_profile": goal_profile,
            "os": discovery.get("os", {}).get("id", "unknown"),
            "version_hint": discovery.get("os", {}).get("version_id", ""),
            "timestamp": utc_now_iso(),
            "source_run_id": plan.get("meta", {}).get("source_run_id", str(uuid.uuid4())),
        },
        "queries": queries_result.get("queries", []),
    }

    return result


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_plan(plan: dict) -> list[str]:
    """Validate plan structure."""
    required = [
        "meta",
        "deployment",
        "sizing",
        "parameters",
        "environment_use",
        "security_basics",
        "observability",
        "unknowns",
        "risks",
        "next_steps",
    ]
    return [k for k in required if k not in plan]


def validate_queries(qobj: dict) -> list[str]:
    """Validate queries structure."""
    required = ["meta", "queries"]
    return [k for k in required if k not in qobj]


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------

def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Planning agent that creates configuration plans."
    )
    parser.add_argument("--target", default=None, help="Target software name")
    parser.add_argument("--goal-profile", default="high-performance", help="Goal profile")
    parser.add_argument("--performance-model", default=None, help="Path to performance model JSON")
    parser.add_argument("--use-performance-model", action="store_true", help="Include performance model")
    parser.add_argument("--model", default=None, help="LLM model to use")
    parser.add_argument("--temperature", type=float, default=0.0, help="LLM temperature")
    parser.add_argument("--max-parameters", type=int, default=None, help="Soft limit for total parameters (critical + recommended)")
    parser.add_argument("--reflect", action="store_true", help="Enable reflection (unused in modular mode)")

    args = parser.parse_args()

    ensure_dirs()

    print(f"[planning] Starting modular planning agent...", flush=True)
    print(f"[planning] Output directory: {OUT_DIR}", flush=True)

    # Load discovery data
    discovery = safe_load_discovery()
    print("[planning] Loaded discovery data.", flush=True)

    # Determine target
    target = args.target or discovery.get("target", {}).get("name") or "nginx"
    print(f"[planning] Target: {target}", flush=True)
    print(f"[planning] Goal profile: {args.goal_profile}", flush=True)

    # Load performance model if requested
    performance_model: dict = {}
    if args.use_performance_model:
        print(f"[planning] Loading performance model from '{args.performance_model}'...", flush=True)
        performance_model = read_performance_model(args.performance_model)
        print("[planning] Performance model loaded.", flush=True)
    else:
        print("[planning] Running without performance model.", flush=True)

    append_log("CONTEXT", {
        "target": target,
        "goal_profile": args.goal_profile,
        "has_performance_model": bool(performance_model),
    })

    # Generate plan (Phases 1-6)
    plan = generate_plan(
        discovery=discovery,
        target=target,
        goal_profile=args.goal_profile,
        performance_model=performance_model,
        model=args.model,
        temperature=args.temperature,
        max_parameters=args.max_parameters,
    )

    # Validate and save plan
    missing_plan = validate_plan(plan)
    if missing_plan:
        print(f"[planning] Validation warnings - missing keys: {missing_plan}", flush=True)
        plan.setdefault("_validation", {})["missing_keys"] = missing_plan

    write_json(PLAN_PATH, plan)
    append_log("PLAN_RESULT", plan)
    print(f"[planning] Plan saved to: {PLAN_PATH}", flush=True)

    # Generate queries (Phase 7)
    queries = generate_queries(
        discovery=discovery,
        target=target,
        goal_profile=args.goal_profile,
        plan=plan,
        performance_model=performance_model,
        model=args.model,
        temperature=args.temperature,
    )

    # Validate and save queries
    missing_q = validate_queries(queries)
    if missing_q:
        print(f"[planning] Query validation warnings - missing keys: {missing_q}", flush=True)
        queries.setdefault("_validation", {})["missing_keys"] = missing_q

    write_json(QUERY_PATH, queries)
    append_log("QUERIES_RESULT", queries)
    print(f"[planning] Queries saved to: {QUERY_PATH}", flush=True)

    # Summary
    print(f"[planning] Summary:", flush=True)
    print(f"[planning]   Deployment: {plan.get('deployment', {}).get('mode', 'unknown')}", flush=True)
    print(f"[planning]   Critical params: {len(plan.get('parameters', {}).get('critical', []))}", flush=True)
    print(f"[planning]   Recommended params: {len(plan.get('parameters', {}).get('recommended', []))}", flush=True)
    print(f"[planning]   Queries: {len(queries.get('queries', []))}", flush=True)
    print("[planning] Done!", flush=True)


if __name__ == "__main__":
    main()
