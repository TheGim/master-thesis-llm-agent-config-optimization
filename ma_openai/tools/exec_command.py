import subprocess

def exec_command(args: dict) -> dict:
    cmd = args.get("command")
    if not cmd:
        return {"error": "missing 'command' argument"}

    try:
        result = subprocess.run(
            cmd,
            shell=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return {
            "command": cmd,
            "stdout": result.stdout.strip(),
            "stderr": result.stderr.strip(),
            "exit_code": result.returncode,
        }
    except Exception as e:
        return {"error": str(e)}