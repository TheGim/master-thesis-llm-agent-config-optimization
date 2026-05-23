"""Extract default configs from Docker images.

This module provides a generic way to extract default configuration files
from Docker images. Instead of hardcoding example configs in prompts,
we fetch the actual default config from the Docker image being used.

This ensures:
1. The LLM sees what a real working config looks like
2. No software-specific hardcoding in prompts
3. Easy to extend for new software (just add to DOCKER_CONFIG_PATHS)
"""
import subprocess
from typing import Optional


# Map software names to Docker image and config path
# Format: {"software_name": {"image": "image:tag", "path": "/path/to/config"}}
DOCKER_CONFIG_PATHS = {
    # Web servers
    "apache": {"image": "httpd:latest", "path": "/usr/local/apache2/conf/httpd.conf"},
    "httpd": {"image": "httpd:latest", "path": "/usr/local/apache2/conf/httpd.conf"},
    "nginx": {"image": "nginx:latest", "path": "/etc/nginx/nginx.conf"},

    # Databases
    "mysql": {"image": "mysql:latest", "path": "/etc/my.cnf"},
    "mariadb": {"image": "mariadb:latest", "path": "/etc/mysql/my.cnf"},
    "mysql-mariadb": {"image": "mariadb:latest", "path": "/etc/mysql/my.cnf"},  # Combined target name
    "postgres": {"image": "postgres:latest", "path": "/usr/share/postgresql/postgresql.conf.sample"},
    "postgresql": {"image": "postgres:latest", "path": "/usr/share/postgresql/postgresql.conf.sample"},
    "postgresql-evo": {"image": "postgres:latest", "path": "/usr/share/postgresql/postgresql.conf.sample"},  # For performance model

    # Caching
    "redis": {"image": "redis:latest", "path": "/usr/local/etc/redis/redis.conf"},
    "memcached": {"image": "memcached:latest", "path": None},  # memcached uses CLI flags, no config file
}


# Map software names to Docker Hub documentation URLs
# Documentation is in GitHub docker-library/docs repo (raw content)
DOCKER_DOCS_URLS = {
    # Web servers
    "apache": "https://raw.githubusercontent.com/docker-library/docs/master/httpd/content.md",
    "httpd": "https://raw.githubusercontent.com/docker-library/docs/master/httpd/content.md",
    "nginx": "https://raw.githubusercontent.com/docker-library/docs/master/nginx/content.md",

    # Databases
    "mysql": "https://raw.githubusercontent.com/docker-library/docs/master/mysql/content.md",
    "mariadb": "https://raw.githubusercontent.com/docker-library/docs/master/mariadb/content.md",
    "mysql-mariadb": "https://raw.githubusercontent.com/docker-library/docs/master/mariadb/content.md",
    "postgres": "https://raw.githubusercontent.com/docker-library/docs/master/postgres/content.md",
    "postgresql": "https://raw.githubusercontent.com/docker-library/docs/master/postgres/content.md",
    "postgresql-evo": "https://raw.githubusercontent.com/docker-library/docs/master/postgres/content.md",

    # Caching
    "redis": "https://raw.githubusercontent.com/docker-library/docs/master/redis/content.md",
}


def _extract_essential_httpd_config(full_config: str) -> str:
    """Extract only essential parts from httpd.conf for a minimal working config."""
    lines = full_config.split('\n')
    essential_lines = []
    in_essential_block = False
    block_depth = 0

    # Patterns for essential directives
    essential_patterns = [
        'ServerRoot', 'Listen', 'LoadModule', 'User', 'Group',
        'ServerName', 'DocumentRoot', 'ErrorLog', 'LogLevel',
        '<Directory', '</Directory>', '<IfModule', '</IfModule>',
        'Require', 'DirectoryIndex', 'TypesConfig',
    ]

    for line in lines:
        stripped = line.strip()

        # Track block depth
        if stripped.startswith('<') and not stripped.startswith('</') and not stripped.startswith('<!'):
            block_depth += 1
            in_essential_block = any(p in stripped for p in ['<Directory', '<IfModule'])
        if stripped.startswith('</'):
            if in_essential_block and block_depth == 1:
                essential_lines.append(line)
            block_depth = max(0, block_depth - 1)
            if block_depth == 0:
                in_essential_block = False
            continue

        # Include essential directives or lines inside essential blocks
        if any(stripped.startswith(p) for p in essential_patterns) or in_essential_block:
            essential_lines.append(line)

    return '\n'.join(essential_lines)


def extract_docker_default_config(target: str, max_chars: int = 2000) -> Optional[str]:
    """Extract essential config from Docker image.

    Args:
        target: Software name (e.g., "apache", "nginx", "mysql")
        max_chars: Maximum characters to return (truncates if longer)

    Returns:
        The essential config content, or None if extraction fails.
    """
    target_lower = target.lower()

    if target_lower not in DOCKER_CONFIG_PATHS:
        print(f"[docker_config] No config path known for '{target}'", flush=True)
        return None

    info = DOCKER_CONFIG_PATHS[target_lower]

    if info["path"] is None:
        print(f"[docker_config] {target} doesn't use a config file", flush=True)
        return None

    image = info["image"]
    config_path = info["path"]

    print(f"[docker_config] Extracting essential config from {image}:{config_path}", flush=True)

    cmd = f"docker run --rm {image} cat {config_path}"

    try:
        result = subprocess.run(
            cmd,
            shell=True,
            capture_output=True,
            text=True,
            timeout=60,
        )

        if result.returncode == 0 and result.stdout.strip():
            full_config = result.stdout

            # Extract only essential parts for httpd
            if target_lower in ("apache", "httpd"):
                content = _extract_essential_httpd_config(full_config)
            else:
                # For other software, just truncate
                content = full_config

            if len(content) > max_chars:
                content = content[:max_chars] + "\n... [truncated]"

            print(f"[docker_config] Extracted {len(content)} chars (essential) from {image}", flush=True)
            return content
        else:
            stderr = result.stderr.strip()[:200] if result.stderr else "No error message"
            print(f"[docker_config] Extraction failed: {stderr}", flush=True)
            return None

    except subprocess.TimeoutExpired:
        print(f"[docker_config] Timeout extracting from {image}", flush=True)
        return None
    except Exception as e:
        print(f"[docker_config] Error extracting from {image}: {e}", flush=True)
        return None


def get_docker_image_for_target(target: str) -> Optional[str]:
    """Get the Docker image name for a target software.

    Args:
        target: Software name (e.g., "apache", "nginx")

    Returns:
        Docker image name (e.g., "httpd:latest") or None if unknown.
    """
    target_lower = target.lower()
    if target_lower in DOCKER_CONFIG_PATHS:
        return DOCKER_CONFIG_PATHS[target_lower]["image"]
    return None


def get_config_path_for_target(target: str) -> Optional[str]:
    """Get the config file path inside the Docker container.

    Args:
        target: Software name (e.g., "apache", "nginx")

    Returns:
        Config file path (e.g., "/etc/nginx/nginx.conf") or None if unknown.
    """
    target_lower = target.lower()
    if target_lower in DOCKER_CONFIG_PATHS:
        return DOCKER_CONFIG_PATHS[target_lower]["path"]
    return None


def _extract_env_var_section(markdown: str) -> Optional[str]:
    """Extract environment variable documentation from markdown content.

    Args:
        markdown: Full markdown content from Docker Hub docs

    Returns:
        Extracted environment variable section, or None if not found.
    """
    lines = markdown.split('\n')
    in_env_section = False
    env_lines = []
    section_depth = 0

    for line in lines:
        line_lower = line.lower()

        # Look for environment variable section headers
        if any(h in line_lower for h in ['# environment', '## environment', '### environment']):
            in_env_section = True
            section_depth = line.count('#')
            env_lines.append(line)
            continue

        # Stop at next section of same or higher level
        if in_env_section and line.startswith('#'):
            current_depth = len(line) - len(line.lstrip('#'))
            if current_depth <= section_depth and 'environment' not in line_lower:
                break

        if in_env_section:
            env_lines.append(line)

    if env_lines:
        return '\n'.join(env_lines)

    # Fallback: search for env var patterns like MARIADB_*, MYSQL_*, etc.
    env_patterns = []
    for line in lines:
        if any(p in line for p in ['MARIADB_', 'MYSQL_', 'POSTGRES_', 'REDIS_', 'NGINX_']):
            env_patterns.append(line)

    if env_patterns:
        return "Environment Variables found:\n" + '\n'.join(env_patterns[:50])

    return None


def extract_docker_env_docs(target: str, max_chars: int = 4000) -> Optional[str]:
    """Extract environment variable documentation from Docker Hub docs.

    Fetches the official Docker image documentation from GitHub (docker-library/docs)
    and extracts the environment variable section.

    Args:
        target: Software name (e.g., "mariadb", "mysql", "nginx")
        max_chars: Maximum characters to return

    Returns:
        Environment variable documentation, or None if not available.
    """
    import requests

    target_lower = target.lower()

    if target_lower not in DOCKER_DOCS_URLS:
        print(f"[docker_config] No Docker docs URL for '{target}'", flush=True)
        return None

    url = DOCKER_DOCS_URLS[target_lower]
    print(f"[docker_config] Fetching Docker docs from {url}", flush=True)

    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        content = response.text

        # Extract environment variable section
        env_section = _extract_env_var_section(content)

        if not env_section:
            print(f"[docker_config] No environment variable section found in docs", flush=True)
            return None

        if len(env_section) > max_chars:
            env_section = env_section[:max_chars] + "\n... [truncated]"

        print(f"[docker_config] Extracted {len(env_section)} chars of env var docs", flush=True)
        return env_section

    except Exception as e:
        print(f"[docker_config] Error fetching Docker docs: {e}", flush=True)
        return None


if __name__ == "__main__":
    # Test extraction
    import sys

    target = sys.argv[1] if len(sys.argv) > 1 else "apache"
    test_env_docs = "--env-docs" in sys.argv

    print(f"Testing extraction for: {target}")
    print("=" * 60)

    if test_env_docs:
        print("\n--- Environment Variable Documentation ---\n")
        env_docs = extract_docker_env_docs(target)
        if env_docs:
            print(env_docs[:3000])
            print("..." if len(env_docs) > 3000 else "")
        else:
            print("No environment variable docs found!")
    else:
        print("\n--- Config File ---\n")
        config = extract_docker_default_config(target)
        if config:
            print(config[:2000])
            print("..." if len(config) > 2000 else "")
        else:
            print("Extraction failed!")

        print("\n--- Environment Variable Documentation ---\n")
        env_docs = extract_docker_env_docs(target)
        if env_docs:
            print(env_docs[:2000])
            print("..." if len(env_docs) > 2000 else "")
        else:
            print("No environment variable docs found!")
