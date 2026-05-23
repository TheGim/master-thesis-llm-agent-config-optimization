from typing import Any, Dict

def detect_os(_: Dict[str, Any] | None = None) -> Dict[str, Any]:
    result: Dict[str, Any] = {"detected": {}, "raw": {}}
    os_release_path = "/etc/os-release"
    issue_path = "/etc/issue"

    try:
        with open(os_release_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
        result["raw"]["os_release"] = text

        data: Dict[str, str] = {}
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            v = v.strip().strip('"').strip("'")
            data[k.strip()] = v

        result["detected"] = {
            "id": data.get("ID"),
            "name": data.get("PRETTY_NAME") or data.get("NAME"),
            "version_id": data.get("VERSION_ID"),
            "id_like": data.get("ID_LIKE"),
            "source": os_release_path,
        }
    except Exception as e:
        result["detected"] = {"error": str(e), "source": os_release_path}

    try:
        with open(issue_path, "r", encoding="utf-8", errors="ignore") as f:
            txt = f.read()
        result["raw"]["issue"] = txt
    except Exception:
        pass

    return result