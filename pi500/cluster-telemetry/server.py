import json
import os
import shutil
import sqlite3
import subprocess
import urllib.error
import urllib.request
from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
import uvicorn

DB_PATH = "/opt/mcp-lab/data/lab_state.db"
ALLOWED_SERVICES = {"mcp-core.service", "mcp-telemetry.service", "tailscaled.service"}
DEFAULT_WINDOWS_OLLAMA_URL = os.getenv("WINDOWS_OLLAMA_URL", "http://localhost:11434").rstrip("/")

mcp = MCPServer("pi500-cluster-telemetry")

security = TransportSecuritySettings(
    enable_dns_rebinding_protection=False,
)


def _read_pi_temp_c() -> float | None:
    try:
        out = subprocess.check_output(["vcgencmd", "measure_temp"], text=True, timeout=3).strip()
        if "=" in out and "'" in out:
            return float(out.split("=", 1)[1].split("'", 1)[0])
    except Exception:
        pass
    try:
        with open("/sys/class/thermal/thermal_zone0/temp", "r", encoding="utf-8") as f:
            return round(int(f.read().strip()) / 1000.0, 2)
    except Exception:
        return None


def _read_meminfo_mb() -> dict[str, int]:
    info: dict[str, int] = {}
    with open("/proc/meminfo", "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split(":")
            if len(parts) == 2:
                key = parts[0].strip()
                val_kb = int(parts[1].strip().split()[0])
                info[key] = val_kb // 1024
    return {
        "mem_total_mb": info.get("MemTotal", 0),
        "mem_available_mb": info.get("MemAvailable", 0),
        "mem_used_mb": max(0, info.get("MemTotal", 0) - info.get("MemAvailable", 0)),
    }


def _http_get_json(url: str, timeout_s: float = 5.0) -> tuple[bool, dict | str]:
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
            return True, json.loads(raw)
    except urllib.error.HTTPError as e:
        return False, f"HTTP {e.code}: {e.reason}"
    except urllib.error.URLError as e:
        return False, f"Connection error: {e.reason}"
    except Exception as e:
        return False, f"Unexpected error: {e}"


@mcp.tool()
def get_pi_health() -> dict:
    """Read-only Pi 500 hardware health: CPU load, memory headroom, disk space, and SoC temperature."""
    load_1, load_5, load_15 = os.getloadavg()
    disk = shutil.disk_usage("/")
    mem = _read_meminfo_mb()
    return {
        "host": os.uname().nodename,
        "temp_c": _read_pi_temp_c(),
        "load_avg": {"1m": round(load_1, 2), "5m": round(load_5, 2), "15m": round(load_15, 2)},
        "memory": mem,
        "disk_root": {
            "total_gb": round(disk.total / (1024**3), 2),
            "free_gb": round(disk.free / (1024**3), 2),
            "used_pct": round(((disk.total - disk.free) / disk.total) * 100, 1),
        },
    }


@mcp.tool()
def get_service_status(service_name: str = "mcp-core.service") -> dict:
    """Read-only systemd status check for allowlisted Pi 500 services."""
    if service_name not in ALLOWED_SERVICES:
        return {
            "error": f"Service '{service_name}' is not allowlisted.",
            "allowed_services": sorted(ALLOWED_SERVICES),
        }
    active = subprocess.run(
        ["systemctl", "is-active", service_name],
        capture_output=True,
        text=True,
        timeout=5,
    )
    props = subprocess.run(
        ["systemctl", "show", service_name, "--property=MainPID,ActiveState,SubState"],
        capture_output=True,
        text=True,
        timeout=5,
    )
    kv: dict[str, str] = {}
    for line in props.stdout.strip().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            kv[k] = v
    return {
        "service": service_name,
        "is_active": active.stdout.strip(),
        "main_pid": kv.get("MainPID", "0"),
        "active_state": kv.get("ActiveState", "unknown"),
        "sub_state": kv.get("SubState", "unknown"),
    }


@mcp.tool()
def get_sqlite_stats(topic: str | None = None) -> dict:
    """Read-only summary of notes stored in the Pi 500 SQLite database."""
    if not os.path.exists(DB_PATH):
        return {"exists": False, "db_path": DB_PATH, "total_notes": 0, "by_topic": []}

    uri = f"file:{DB_PATH}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        conn.row_factory = sqlite3.Row
        tables = {
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "notes" not in tables:
            return {"exists": True, "db_path": DB_PATH, "total_notes": 0, "by_topic": []}

        if topic:
            total = conn.execute(
                "SELECT COUNT(*) FROM notes WHERE topic LIKE ?", (f"%{topic}%",)
            ).fetchone()[0]
            by_topic_rows = conn.execute(
                "SELECT topic, COUNT(*) AS count, MAX(created_at) AS latest_at "
                "FROM notes WHERE topic LIKE ? GROUP BY topic ORDER BY count DESC",
                (f"%{topic}%",),
            ).fetchall()
        else:
            total = conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0]
            by_topic_rows = conn.execute(
                "SELECT topic, COUNT(*) AS count, MAX(created_at) AS latest_at "
                "FROM notes GROUP BY topic ORDER BY count DESC"
            ).fetchall()

        latest_row = conn.execute(
            "SELECT id, created_at, topic FROM notes ORDER BY id DESC LIMIT 1"
        ).fetchone()

    return {
        "exists": True,
        "db_path": DB_PATH,
        "total_notes": total,
        "latest_note": dict(latest_row) if latest_row else None,
        "by_topic": [dict(r) for r in by_topic_rows],
    }


@mcp.tool()
def get_windows_ollama_status() -> dict:
    """Read-only check of Windows Ollama installed models (/api/tags) and loaded GPU residency (/api/ps)."""
    base = DEFAULT_WINDOWS_OLLAMA_URL
    tags_ok, tags_data = _http_get_json(f"{base}/api/tags")
    ps_ok, ps_data = _http_get_json(f"{base}/api/ps")

    installed_models: list[dict] = []
    if tags_ok and isinstance(tags_data, dict):
        for m in tags_data.get("models", []):
            size_bytes = int(m.get("size") or 0)
            installed_models.append({
                "name": m.get("name"),
                "size_gb": round(size_bytes / (1024**3), 2),
                "modified_at": m.get("modified_at"),
            })

    running_models: list[dict] = []
    if ps_ok and isinstance(ps_data, dict):
        for m in ps_data.get("models", []):
            size_bytes = int(m.get("size") or 0)
            vram_bytes = int(m.get("size_vram") or 0)
            gpu_pct = round((vram_bytes / size_bytes) * 100, 1) if size_bytes > 0 else 0.0
            running_models.append({
                "name": m.get("name"),
                "model": m.get("model"),
                "total_size_gb": round(size_bytes / (1024**3), 2),
                "vram_gb": round(vram_bytes / (1024**3), 2),
                "gpu_offload_pct": gpu_pct,
                "expires_at": m.get("expires_at"),
            })

    return {
        "ollama_url": base,
        "reachable": bool(tags_ok or ps_ok),
        "tags_ok": tags_ok,
        "tags_error": None if tags_ok else tags_data,
        "ps_ok": ps_ok,
        "ps_error": None if ps_ok else ps_data,
        "installed_models": installed_models,
        "running_models": running_models,
    }


if __name__ == "__main__":
    app = mcp.streamable_http_app(host="0.0.0.0", transport_security=security)
    uvicorn.run(app, host="0.0.0.0", port=8001)
