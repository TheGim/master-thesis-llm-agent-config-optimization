import json
from typing import Tuple
from .detect_os import detect_os
from .exec_command import exec_command

# Registry = Python-Funktionen
TOOL_REGISTRY = {
    "detect_os": detect_os,
    "exec_command": exec_command,
}

# Definitions = Metadaten fürs LLM
TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "detect_os",
            "description": "Inspect /etc to detect Linux distribution and version.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "exec_command",
            "description": "Execute a shell command on the local machine and return stdout/stderr.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Shell command to execute (e.g. 'date').",
                    },
                },
                "required": ["command"],
            },
        },
    },
]

# Dispatcher für wrapper.py
def execute_tool(name: str, arguments_json: str) -> Tuple[str, str]:
    try:
        func = TOOL_REGISTRY[name]
    except KeyError:
        return name, json.dumps({"error": f"unknown tool: {name}"})
    try:
        import json as js
        args = js.loads(arguments_json or "{}")
    except Exception:
        args = {}
    out = func(args)
    return name, json.dumps(out, ensure_ascii=False)