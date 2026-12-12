"""Filesystem layout of the repository and of the files lai installs."""

import os
import socket
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent
TEMPLATES_DIR = PACKAGE_DIR / "templates"

REGISTRY_FILE = REPO_ROOT / "models.py"
"""The fallback registry, used when no host file below matches this machine."""
HOSTS_DIR = REPO_ROOT / "hosts"
"""Per-machine registries, named `<hostname>.py`, so one checkout serves every box."""
REGISTRY_ENV = "LAI_REGISTRY"

def registry_file(environ: dict[str, str] | None = None, hostname: str | None = None) -> Path:
    """The registry this machine uses: $LAI_REGISTRY if set, else
    hosts/<hostname>.py if it exists, else models.py."""
    environ = os.environ if environ is None else environ
    override = environ.get(REGISTRY_ENV)
    if override:
        return Path(override).expanduser()
    host_file = HOSTS_DIR / f"{hostname or socket.gethostname()}.py"
    return host_file if host_file.exists() else REGISTRY_FILE


LDR_ENV_FILE = REPO_ROOT / "ldr.env"
LDR_SCRIPT = REPO_ROOT / "bin/ldr"
LAI_BIN = REPO_ROOT / "bin/lai"
NO_OPEN_BIN_DIR = PACKAGE_DIR / "no-open-bin"
COMPOSE_FILE = REPO_ROOT / "compose.yaml"
MCPO_VENV = REPO_ROOT / ".venv-mcpo"
JARVIS_DIR = REPO_ROOT / "jarvis"
JARVIS_VENV = REPO_ROOT / ".venv-jarvis"

LAI_CONFIG_DIR = Path.home() / ".config/lai"
OPENCODE_PASSWORD_FILE = LAI_CONFIG_DIR / "opencode.password"
OPEN_WEBUI_SECRET_FILE = LAI_CONFIG_DIR / "open-webui.secret"
JARVIS_SECRET_FILE = LAI_CONFIG_DIR / "jarvis.secret"
JARVIS_DESKTOP_PIDFILE = Path.home() / ".local/share/lai-jarvis/desktop.pid"

GEN_DIR = REPO_ROOT / "gen"
"""Everything `lai gen` writes. Never edited by hand; not committed."""
SWAP_CONFIG = GEN_DIR / "llama-swap.yaml"
ENV_WRAPPER = GEN_DIR / "llama-env.sh"
OPENCODE_GENERATED = GEN_DIR / "opencode.json"
MCPO_CONFIG = GEN_DIR / "mcpo.json"
PROXY_PIDFILE = GEN_DIR / "llama-swap.pid"
PROXY_LOG = GEN_DIR / "llama-swap.log"

SYSTEMD_USER_DIR = Path.home() / ".config/systemd/user"
SYSTEMD_UNIT = SYSTEMD_USER_DIR / "llama-swap.service"
OPENCODE_SYSTEMD_UNIT = SYSTEMD_USER_DIR / "lai-opencode.service"
MCPO_SYSTEMD_UNIT = SYSTEMD_USER_DIR / "lai-mcpo.service"
JARVIS_SYSTEMD_UNIT = SYSTEMD_USER_DIR / "lai-jarvis.service"

def wrapper_path(gen_dir: Path, model_id: str | None = None) -> Path:
    """The shared wrapper, or the one generated for a model with its own binary."""
    return gen_dir / (f"llama-env-{model_id}.sh" if model_id else "llama-env.sh")


def sd_wrapper_path(gen_dir: Path, model_id: str | None = None) -> Path:
    """The shared sd-server wrapper, or one generated for a model with its own binary."""
    return gen_dir / (f"sd-env-{model_id}.sh" if model_id else "sd-env.sh")


def vllm_launcher(gen_dir: Path, model_id: str) -> Path:
    """Where the generated container launcher for a vLLM model lives."""
    return gen_dir / f"vllm-{model_id}.sh"
