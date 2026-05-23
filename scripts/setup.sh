#!/usr/bin/env bash
#
# Setup script for ma-audit project
# Installs system dependencies and Python environment
#
# Usage:
#   ./scripts/setup.sh          # Full setup
#   ./scripts/setup.sh --deps   # Only system dependencies
#   ./scripts/setup.sh --python # Only Python environment
#

set -euo pipefail

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

log_info() { echo -e "${GREEN}[INFO]${NC} $1"; }
log_warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
log_error() { echo -e "${RED}[ERROR]${NC} $1"; }

# Detect package manager
detect_package_manager() {
    if command -v apt-get &> /dev/null; then
        echo "apt"
    elif command -v dnf &> /dev/null; then
        echo "dnf"
    elif command -v yum &> /dev/null; then
        echo "yum"
    elif command -v pacman &> /dev/null; then
        echo "pacman"
    elif command -v zypper &> /dev/null; then
        echo "zypper"
    elif command -v apk &> /dev/null; then
        echo "apk"
    else
        echo "unknown"
    fi
}

# Install system dependencies based on package manager
install_system_deps() {
    local pkg_manager
    pkg_manager=$(detect_package_manager)

    log_info "Detected package manager: $pkg_manager"

    case $pkg_manager in
        apt)
            log_info "Installing dependencies via apt..."
            sudo apt-get update

            # Core tools for discovery agent
            sudo apt-get install -y \
                curl \
                wget \
                jq \
                procps \
                iproute2 \
                lsof \
                net-tools

            # Benchmark tools
            sudo apt-get install -y \
                wrk \
                apache2-utils \
                || log_warn "Some benchmark tools (wrk, ab) may not be available"

            # Database benchmark tools
            # postgresql-client metapackage doesn't include pgbench, need versioned package
            sudo apt-get install -y \
                postgresql-client-16 \
                sysbench \
                mariadb-client \
                || sudo apt-get install -y postgresql-client-15 sysbench mariadb-client \
                || sudo apt-get install -y postgresql-client-14 sysbench mariadb-client \
                || log_warn "Some database benchmark tools may not be available"

            # Note: Video encoders (x264, ffmpeg, libvpx) are NOT installed here.
            # The agent installs and configures them as part of the pipeline.
            # This is analogous to nginx/postgresql - the agent handles installation.

            # Docker (optional)
            if ! command -v docker &> /dev/null; then
                log_info "Docker not found. Install manually if needed for container deployments."
            fi

            # Python build dependencies
            sudo apt-get install -y \
                python3 \
                python3-pip \
                python3-venv \
                python3-dev \
                build-essential
            ;;

        dnf|yum)
            log_info "Installing dependencies via $pkg_manager..."
            sudo $pkg_manager install -y \
                curl \
                wget \
                jq \
                procps-ng \
                iproute \
                lsof \
                net-tools \
                python3 \
                python3-pip \
                python3-devel \
                gcc \
                gcc-c++

            # wrk may need to be built from source on RHEL-based systems
            if ! command -v wrk &> /dev/null; then
                log_warn "wrk not available in repos. Install manually or use ab (httpd-tools)"
                sudo $pkg_manager install -y httpd-tools || true
            fi

            # Database benchmark tools
            sudo $pkg_manager install -y \
                postgresql \
                sysbench \
                mariadb \
                || log_warn "Some database benchmark tools may not be available"

            ;;

        pacman)
            log_info "Installing dependencies via pacman..."
            sudo pacman -Sy --noconfirm \
                curl \
                wget \
                jq \
                procps-ng \
                iproute2 \
                lsof \
                net-tools \
                python \
                python-pip \
                base-devel \
                wrk \
                apache \
                postgresql \
                sysbench \
                mariadb-clients
            ;;

        zypper)
            log_info "Installing dependencies via zypper..."
            sudo zypper install -y \
                curl \
                wget \
                jq \
                procps \
                iproute2 \
                lsof \
                net-tools \
                python3 \
                python3-pip \
                python3-devel \
                gcc \
                gcc-c++

            log_warn "wrk may need to be built from source on openSUSE"
            sudo zypper install -y apache2-utils || true

            # Database benchmark tools
            sudo zypper install -y \
                postgresql \
                sysbench \
                mariadb-client \
                || log_warn "Some database benchmark tools may not be available"

            ;;

        apk)
            log_info "Installing dependencies via apk..."
            sudo apk add --no-cache \
                curl \
                wget \
                jq \
                procps \
                iproute2 \
                lsof \
                net-tools \
                python3 \
                py3-pip \
                build-base \
                wrk \
                apache2-utils \
                postgresql-client \
                sysbench \
                mariadb-client
            ;;

        *)
            log_error "Unknown package manager. Please install dependencies manually:"
            echo "  - curl, wget, jq"
            echo "  - wrk (HTTP benchmarking tool)"
            echo "  - apache2-utils or httpd-tools (for ab/ApacheBench)"
            echo "  - postgresql-client (for pgbench - PostgreSQL benchmarks)"
            echo "  - sysbench (for MySQL/MariaDB benchmarks)"
            echo "  - mariadb-client or mysql-client (for database admin tools)"
            echo "  - python3, pip, venv"
            echo "  Note: Video encoders (x264, ffmpeg, libvpx) are installed by the agent"
            echo "  - docker (optional, for container deployments)"
            return 1
            ;;
    esac

    log_info "System dependencies installed successfully"
}

# Setup Python virtual environment
setup_python_env() {
    local project_root
    project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

    log_info "Setting up Python environment in $project_root"

    cd "$project_root"

    # Create virtual environment if it doesn't exist
    if [ ! -d ".venv" ]; then
        log_info "Creating virtual environment..."
        python3 -m venv .venv
    else
        log_info "Virtual environment already exists"
    fi

    # Activate and install dependencies
    log_info "Installing Python dependencies..."
    source .venv/bin/activate
    pip install --upgrade pip
    pip install -e .

    log_info "Python environment ready"
    echo ""
    echo "To activate the environment, run:"
    echo "  source .venv/bin/activate"
}

# Configure passwordless sudo for test user
# This is required for the pipeline to run service commands without manual password input
setup_passwordless_sudo() {
    local target_user="${1:-$USER}"
    local sudoers_file="/etc/sudoers.d/ma-audit-nopasswd"

    log_info "Configuring passwordless sudo for user: $target_user"

    # Check if already configured
    if [ -f "$sudoers_file" ] && grep -q "$target_user" "$sudoers_file" 2>/dev/null; then
        log_info "Passwordless sudo already configured for $target_user"
        return 0
    fi

    # Create sudoers file with proper permissions
    # Using a separate file in sudoers.d is cleaner than editing /etc/sudoers directly
    log_info "Creating sudoers configuration..."

    # This needs to be run with existing sudo access (will prompt for password once)
    echo "$target_user ALL=(ALL) NOPASSWD: ALL" | sudo tee "$sudoers_file" > /dev/null

    # Set correct permissions (sudoers files MUST be 0440)
    sudo chmod 0440 "$sudoers_file"

    # Validate the sudoers file
    if sudo visudo -c -f "$sudoers_file"; then
        log_info "Passwordless sudo configured successfully"
        log_info "User $target_user can now run sudo commands without password"
    else
        log_error "Invalid sudoers configuration! Removing..."
        sudo rm -f "$sudoers_file"
        return 1
    fi
}

# Remove passwordless sudo (for cleanup)
remove_passwordless_sudo() {
    local sudoers_file="/etc/sudoers.d/ma-audit-nopasswd"

    if [ -f "$sudoers_file" ]; then
        log_info "Removing passwordless sudo configuration..."
        sudo rm -f "$sudoers_file"
        log_info "Passwordless sudo removed"
    else
        log_info "No passwordless sudo configuration found"
    fi
}

# Verify installation
verify_installation() {
    log_info "Verifying installation..."

    local missing=()

    # Check benchmark tools
    if command -v wrk &> /dev/null; then
        log_info "wrk: $(wrk --version 2>&1 | head -1)"
    else
        missing+=("wrk")
    fi

    if command -v ab &> /dev/null; then
        log_info "ab (ApacheBench): available"
    else
        missing+=("ab")
    fi

    # Check database benchmark tools
    if command -v pgbench &> /dev/null; then
        log_info "pgbench: available"
    else
        missing+=("pgbench (postgresql-client)")
    fi

    if command -v sysbench &> /dev/null; then
        log_info "sysbench: $(sysbench --version 2>&1)"
    else
        missing+=("sysbench")
    fi

    if command -v mariadb &> /dev/null || command -v mysql &> /dev/null; then
        log_info "mysql/mariadb client: available"
    else
        missing+=("mariadb-client or mysql-client")
    fi

    # Check video encoder tools (optional - agent installs these when needed)
    if command -v x264 &> /dev/null; then
        log_info "x264: $(x264 --version 2>&1 | head -1)"
    else
        log_warn "x264: not installed (agent will install when needed)"
    fi

    if command -v ffmpeg &> /dev/null; then
        log_info "ffmpeg: $(ffmpeg -version 2>&1 | head -1)"
    else
        log_warn "ffmpeg: not installed (agent will install when needed)"
    fi

    if command -v vpxenc &> /dev/null; then
        log_info "vpxenc (libvpx): available"
    else
        log_warn "vpxenc: not installed (agent will install when needed)"
    fi

    # Check Docker
    if command -v docker &> /dev/null; then
        log_info "docker: $(docker --version)"
    else
        log_warn "docker: not installed (optional)"
    fi

    # Check Python
    if command -v python3 &> /dev/null; then
        log_info "python3: $(python3 --version)"
    else
        missing+=("python3")
    fi

    if [ ${#missing[@]} -gt 0 ]; then
        log_warn "Missing tools: ${missing[*]}"
        log_warn "Some benchmarks may not work without these tools"
    else
        log_info "All required tools are installed"
    fi
}

# Print usage
usage() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  --deps           Install only system dependencies"
    echo "  --python         Setup only Python environment"
    echo "  --verify         Only verify installation"
    echo "  --sudo           Configure passwordless sudo for current user"
    echo "  --sudo=USER      Configure passwordless sudo for specified user"
    echo "  --remove-sudo    Remove passwordless sudo configuration"
    echo "  --help           Show this help message"
    echo ""
    echo "Without options, performs full setup (deps + python)"
    echo ""
    echo "Examples:"
    echo "  $0                    # Full setup"
    echo "  $0 --sudo             # Enable passwordless sudo for \$USER"
    echo "  $0 --sudo=testuser    # Enable passwordless sudo for 'testuser'"
}

# Main
main() {
    local do_deps=false
    local do_python=false
    local do_verify=false
    local do_sudo=false
    local do_remove_sudo=false
    local sudo_user="$USER"

    # Parse arguments
    if [ $# -eq 0 ]; then
        do_deps=true
        do_python=true
        do_verify=true
    else
        while [ $# -gt 0 ]; do
            case $1 in
                --deps)
                    do_deps=true
                    ;;
                --python)
                    do_python=true
                    ;;
                --verify)
                    do_verify=true
                    ;;
                --sudo)
                    do_sudo=true
                    ;;
                --sudo=*)
                    do_sudo=true
                    sudo_user="${1#--sudo=}"
                    ;;
                --remove-sudo)
                    do_remove_sudo=true
                    ;;
                --help|-h)
                    usage
                    exit 0
                    ;;
                *)
                    log_error "Unknown option: $1"
                    usage
                    exit 1
                    ;;
            esac
            shift
        done
    fi

    echo "========================================"
    echo "  ma-audit Project Setup"
    echo "========================================"
    echo ""

    if $do_remove_sudo; then
        remove_passwordless_sudo
        echo ""
    fi

    if $do_sudo; then
        setup_passwordless_sudo "$sudo_user"
        echo ""
    fi

    if $do_deps; then
        install_system_deps
        echo ""
    fi

    if $do_python; then
        setup_python_env
        echo ""
    fi

    if $do_verify; then
        verify_installation
        echo ""
    fi

    log_info "Setup complete!"
}

main "$@"
