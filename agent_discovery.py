import os
import json
from typing import Any, Dict
from ma_openai.wrapper import run_agent


# ---------------------------------------------------------------------------
# Sektor 1: OS
# ---------------------------------------------------------------------------

def build_os_prompt() -> str:
    return """You are a Linux system inspector.

TASK: Detect the operating system of this machine.

PROCEDURE:
1. Call the `detect_os` tool once

OUTPUT (JSON only, no explanations):
{
  "os": {
    "id": "<distribution-id, e.g. ubuntu>",
    "name": "<full name, e.g. Ubuntu 24.04.3 LTS>",
    "version_id": "<version, e.g. 24.04>",
    "id_like": "<related distros, e.g. debian>",
    "source": "/etc/os-release"
  }
}"""


# ---------------------------------------------------------------------------
# Sektor 2: Package Managers
# ---------------------------------------------------------------------------

def build_pkg_managers_prompt(os_info: Dict[str, Any]) -> str:
    return f"""You are a Linux system inspector.

CONTEXT:
- OS: {json.dumps(os_info)}

TASK: Detect which package managers are available on this system.

PROCEDURE based on distribution:
- If id or id_like contains "debian" or "ubuntu": check apt and dpkg
- If they contain "rhel", "centos", "rocky", "alma", "fedora": check dnf, yum, rpm
- If they contain "suse" or "opensuse": check zypper, rpm
- If they contain "arch": check pacman
- If they contain "alpine": check apk

For each manager, run `which <manager>` or `<manager> --version`.
Set to true only if the command succeeds. Set to false if clearly not available.
Only include managers you actually checked.

OUTPUT (JSON only, no explanations):
{{
  "pkg_managers": {{
    "apt": true | false,
    "dpkg": true | false
  }}
}}"""


# ---------------------------------------------------------------------------
# Sektor 3: Target
# ---------------------------------------------------------------------------

def build_target_prompt(os_info: Dict[str, Any], pkg_managers: Dict[str, Any], target_software: str) -> str:
    return f"""You are a Linux system inspector.

CONTEXT:
- OS: {json.dumps(os_info)}
- Package managers: {json.dumps(pkg_managers)}

TASK: Gather metadata about the target software "{target_software}".

PROCEDURE:
1. Determine the package name (usually same as software name)
2. Determine the binary name
3. Determine a detection command (e.g. "{target_software} -v" or "{target_software} --version")
4. Determine typical ports the software listens on

OUTPUT (JSON only, no explanations):
{{
  "target": {{
    "name": "{target_software}",
    "package": "<package name>",
    "binary": "<binary name>",
    "detect_cmd": "<command to detect version>",
    "ports": [<list of typical port numbers>]
  }}
}}"""


# ---------------------------------------------------------------------------
# Sektor 4: Installed
# ---------------------------------------------------------------------------

def build_installed_prompt(target: Dict[str, Any], pkg_managers: Dict[str, Any]) -> str:
    package = target.get("package", target.get("name", ""))
    binary = target.get("binary", package)
    detect_cmd = target.get("detect_cmd", f"{binary} --version")

    return f"""You are a Linux system inspector.

CONTEXT:
- Target: {json.dumps(target)}
- Package managers: {json.dumps(pkg_managers)}

TASK: Check if the target software is installed.

PROCEDURE:
1. Check package installation:
   - For apt/dpkg: run `dpkg -s {package}`
2. Check binary availability: run `which {binary}`
3. Check detection command: run `{detect_cmd}`

OUTPUT (JSON only, no explanations):
{{
  "installed": {{
    "package": true | false,
    "binary": true | false,
    "detect_cmd": true | false,
    "summary": true | false  (true only if all above are true)
  }}
}}"""


# ---------------------------------------------------------------------------
# Sektor 5: Dependencies
# ---------------------------------------------------------------------------

def build_dependencies_prompt(target: Dict[str, Any], installed: Dict[str, Any], pkg_managers: Dict[str, Any]) -> str:
    package = target.get("package", target.get("name", ""))

    return f"""You are a Linux system inspector.

CONTEXT:
- Target: {json.dumps(target)}
- Installed: {json.dumps(installed)}
- Package managers: {json.dumps(pkg_managers)}

TASK: Analyze the dependencies of "{package}".

PROCEDURE for Debian/Ubuntu systems:
1. Get dependency list: run `apt-cache depends {package}`
2. For each dependency, check status: run `dpkg -s <dependency>`
3. Mark as true if installed, false if not installed, add to missing/unknown as appropriate

IMPORTANT:
- Never invent dependency names - only use names from command output
- Even if target is not installed, get dependencies from repository metadata
- Do not return "unknown" without first trying apt-cache

OUTPUT (JSON only, no explanations):
{{
  "dependencies": {{
    "source": "repo",
    "list": ["<dep1>", "<dep2>", ...],
    "status": {{"<dep1>": true | false, "<dep2>": true | false, ...}},
    "missing": ["<dependencies that are not installed>"],
    "unknown": ["<dependencies with unknown status>"]
  }}
}}"""


# ---------------------------------------------------------------------------
# Sektor 6: Ports
# ---------------------------------------------------------------------------

def build_ports_prompt(target: Dict[str, Any]) -> str:
    target_ports = target.get("ports", [80, 443])
    ports_to_check = list(set([80, 443, 8080, 8443, 9080, 9443] + target_ports))

    return f"""You are a Linux system inspector.

CONTEXT:
- Target: {json.dumps(target)}
- Ports to check: {ports_to_check}

TASK: Check which processes are listening on relevant ports.

PROCEDURE:
1. Run `ss -tulnp` to get all listeners
2. For each port in {ports_to_check}, extract listener information
3. If no permission to see process names, set process to "unknown"

OUTPUT (JSON only, no explanations):
{{
  "ports": {{
    "80": [
      {{
        "protocol": "tcp",
        "address": "0.0.0.0:80",
        "process": "nginx" | "apache2" | "unknown",
        "pid": 1234 | null
      }}
    ],
    "443": [],
    ...
  }}
}}

Each port key should be a string. Include all checked ports even if empty array."""


# ---------------------------------------------------------------------------
# Sektor 7: Resources
# ---------------------------------------------------------------------------

def build_resources_prompt() -> str:
    return """You are a Linux system inspector.

TASK: Collect system resource information.

PROCEDURE:
1. CPU info: run `lscpu` or read `/proc/cpuinfo`
2. Memory info: run `free -b`
3. Disk info: run `lsblk -J` and `df -h`
4. Kernel: run `uname -r`
5. Uptime: run `uptime`

IMPORTANT: Do not dump raw command output. Extract and aggregate only relevant fields.

OUTPUT (JSON only, no explanations):
{
  "resources": {
    "cpu": {
      "model_name": "<string>",
      "vendor_id": "<string>",
      "logical_cpus": <number>,
      "cores_per_socket": <number | null>,
      "sockets": <number | null>,
      "threads_per_core": <number | null>,
      "arch": "<string>",
      "flags": ["sse", "sse2", "aes", "avx", ...]
    },
    "memory": {
      "total_bytes": <number>,
      "available_bytes": <number>,
      "swap_total_bytes": <number>,
      "swap_free_bytes": <number>
    },
    "disks": [
      {
        "device": "<string>",
        "type": "ssd" | "hdd" | "disk" | "part" | "lvm",
        "size_gb": <number>,
        "fs": "<string | null>",
        "mountpoint": "<string | null>",
        "used_percent": <number | null>
      }
    ],
    "kernel": {
      "release": "<string>"
    },
    "uptime": {
      "seconds": <number | null>,
      "load_avg": [<1min>, <5min>, <15min>] | null
    }
  }
}"""


# ---------------------------------------------------------------------------
# Sektor 8: System Load
# ---------------------------------------------------------------------------

def build_system_load_prompt() -> str:
    return """You are a Linux system inspector.

TASK: Capture current system load and resource utilization.

PROCEDURE:
1. CPU utilization: run `top -bn1 | head -5` or `cat /proc/stat`
2. Memory usage: run `free -b` and calculate percentages
3. Process count: run `ps aux --no-headers | wc -l`
4. Top CPU consumers: run `ps aux --sort=-%cpu --no-headers | head -5`
5. Top memory consumers: run `ps aux --sort=-%mem --no-headers | head -5`
6. Load average: run `cat /proc/loadavg`

IMPORTANT:
- Extract only the relevant numeric values
- For top consumers, extract process name, CPU%, MEM%, and PID
- Calculate percentages where needed

OUTPUT (JSON only, no explanations):
{
  "system_load": {
    "timestamp": "<ISO 8601 timestamp, e.g. 2025-01-15T14:30:00>",
    "cpu": {
      "user_percent": <number>,
      "system_percent": <number>,
      "idle_percent": <number>,
      "iowait_percent": <number | null>
    },
    "memory": {
      "total_bytes": <number>,
      "used_bytes": <number>,
      "available_bytes": <number>,
      "used_percent": <number>,
      "swap_used_percent": <number | null>
    },
    "load_average": {
      "1min": <number>,
      "5min": <number>,
      "15min": <number>
    },
    "processes": {
      "total": <number>,
      "running": <number | null>
    },
    "top_cpu_consumers": [
      {"name": "<process name>", "cpu_percent": <number>, "mem_percent": <number>, "pid": <number>}
    ],
    "top_mem_consumers": [
      {"name": "<process name>", "cpu_percent": <number>, "mem_percent": <number>, "pid": <number>}
    ]
  }
}"""


# ---------------------------------------------------------------------------
# Sektor 9: Environment
# ---------------------------------------------------------------------------

def build_environment_prompt() -> str:
    return """You are a Linux system inspector.

TASK: Detect virtualization and container environment.

PROCEDURE:
1. Detect virtualization: run `systemd-detect-virt` or inspect `/proc/1/environ`
2. Check cgroup limits under `/sys/fs/cgroup`
3. CRITICAL - Container detection (MANDATORY, run ALL these commands):
   - `which docker` - if exit code 0: docker = true
   - `systemctl is-active docker` - if "active": add "docker" to active array
   - `which podman` - if exit code 0: podman = true
   - `which containerd` - if exit code 0: containerd = true
   - `which nerdctl` - if exit code 0: nerdctl = true
   - `which kubelet` - if exit code 0: kubelet = true
4. If docker is active, run: `docker ps --format '{{.Names}}|{{.Image}}|{{.Ports}}|{{.Status}}'`

OUTPUT (JSON only, no explanations):
{
  "environment": {
    "virtualization": "kvm" | "qemu" | "vmware" | "hyperv" | "bare-metal" | "unknown",
    "cgroup_limits": {
      "cpu_quota": "unlimited" | <number>,
      "memory_limit_bytes": "unlimited" | <number>
    },
    "container": {
      "docker": true | false,
      "containerd": true | false,
      "podman": true | false,
      "nerdctl": true | false,
      "kubelet": true | false,
      "active": ["docker", ...],
      "running_containers": [
        {
          "name": "<container name>",
          "image": "<image name>",
          "ports": ["host:container", ...],
          "status": "<status string>"
        }
      ]
    }
  }
}"""


# ---------------------------------------------------------------------------
# JSON Extraction Helper
# ---------------------------------------------------------------------------

def extract_json(text: str) -> str:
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


# ---------------------------------------------------------------------------
# Sector Runner with Retry Logic
# ---------------------------------------------------------------------------

def run_sector(
    sector_name: str,
    system_prompt: str,
    user_prompt: str = "Execute the task as instructed.",
    max_retries: int = 3,
) -> Dict[str, Any]:
    """Run a single sector with retry logic."""
    last_error = None

    for _ in range(max_retries):
        try:
            res = run_agent(
                agent_name=f"discovery_{sector_name}",
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                log_to_file=True,
            )
            raw_text = res.get("text") or ""
            cleaned = extract_json(raw_text)
            parsed = json.loads(cleaned)
            return parsed
        except json.JSONDecodeError as e:
            last_error = e
            continue
        except Exception as e:
            last_error = e
            continue

    raise RuntimeError(f"Sector '{sector_name}' failed after {max_retries} attempts: {last_error}")


# ---------------------------------------------------------------------------
# Main Discovery Orchestration
# ---------------------------------------------------------------------------

def run_discovery(target_software_name: str, reflect: bool = False) -> Dict[str, Any]:
    """Run discovery in sequential phases, building JSON incrementally."""
    result = {}

    # Phase 1: OS
    os_result = run_sector("os", build_os_prompt())
    result["os"] = os_result.get("os", {})

    # Phase 2: Package Managers
    pkg_result = run_sector("pkg_managers", build_pkg_managers_prompt(result["os"]))
    result["pkg_managers"] = pkg_result.get("pkg_managers", {})

    # Phase 3: Target
    target_result = run_sector("target", build_target_prompt(result["os"], result["pkg_managers"], target_software_name))
    result["target"] = target_result.get("target", {"name": target_software_name})

    # Phase 4: Installed
    installed_result = run_sector("installed", build_installed_prompt(result["target"], result["pkg_managers"]))
    result["installed"] = installed_result.get("installed", {})

    # Phase 5: Dependencies
    deps_result = run_sector("dependencies", build_dependencies_prompt(result["target"], result["installed"], result["pkg_managers"]))
    result["dependencies"] = deps_result.get("dependencies", {})

    # Phase 6: Ports
    ports_result = run_sector("ports", build_ports_prompt(result["target"]))
    result["ports"] = ports_result.get("ports", {})

    # Phase 7: Resources
    resources_result = run_sector("resources", build_resources_prompt())
    result["resources"] = resources_result.get("resources", {})

    # Phase 8: System Load
    system_load_result = run_sector("system_load", build_system_load_prompt())
    result["system_load"] = system_load_result.get("system_load", {})

    # Phase 9: Environment
    env_result = run_sector("environment", build_environment_prompt())
    result["environment"] = env_result.get("environment", {})

    return {
        "result": result,
    }


# ---------------------------------------------------------------------------
# File Writer
# ---------------------------------------------------------------------------

def write_audit_file(target_software_name: str = "nginx", reflect: bool = False) -> str:
    discovery = run_discovery(target_software_name=target_software_name, reflect=reflect)
    result = discovery.get("result", {})
    out_dir = os.environ.get("MA_OUT_DIR", "out")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "agent_discovery_audit.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    return path


if __name__ == "__main__":
    write_audit_file(target_software_name="nginx", reflect=False)
