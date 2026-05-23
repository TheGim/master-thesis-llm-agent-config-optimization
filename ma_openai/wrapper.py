import os
import json
import uuid
import logging
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv
from openai import OpenAI
from .tools.registry import TOOL_DEFINITIONS, execute_tool

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logger() -> logging.Logger:
    load_dotenv(override=True)
    log = logging.getLogger("ma_wrapper")
    level = os.environ.get("MA_LOG_LEVEL", "INFO").upper()
    log.setLevel(getattr(logging, level, logging.INFO))
    if not log.handlers:
        sh = logging.StreamHandler()
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
        sh.setFormatter(fmt)
        log.addHandler(sh)
    return log


LOGGER = setup_logger()


def get_agent_logger(agent_name: str) -> logging.Logger:
    load_dotenv(override=True)
    log = logging.getLogger(f"agent_{agent_name}")
    level = os.environ.get("MA_LOG_LEVEL", "INFO").upper()
    log.setLevel(getattr(logging, level, logging.INFO))
    if not log.handlers:
        log_dir = os.environ.get("MA_LOG_DIR", "logs")
        os.makedirs(log_dir, exist_ok=True)
        fh = logging.FileHandler(os.path.join(log_dir, f"{agent_name}.log"), encoding="utf-8")
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        fh.setFormatter(fmt)
        log.addHandler(fh)
    return log


def normalize_tool_trace_for_log(tool_trace: Any) -> Any:
    normalized = []
    for entry in tool_trace or []:
        try:
            e = dict(entry)
        except Exception:
            normalized.append(entry)
            continue
        for key in ("arguments", "output"):
            val = e.get(key)
            if isinstance(val, str):
                try:
                    parsed = json.loads(val)
                    e[key] = parsed
                except json.JSONDecodeError:
                    e[key] = val
        normalized.append(e)
    return normalized


def log_agent_run(
    agent_name: str,
    run_id: Any,
    model: Any,
    reflect: bool,
    system_prompt: str,
    user_prompt: str,
    response: Dict[str, Any],
) -> None:
    log = get_agent_logger(agent_name)
    text = response.get("text") or ""
    reflection = response.get("reflection")
    tool_trace = response.get("tool_trace") or []

    log.info(
        "run agent=%s run_id=%s model=%s reflect=%s",
        agent_name,
        run_id,
        model,
        reflect,
    )
    log.info("system_prompt:\n%s", system_prompt)
    log.info("user_prompt:\n%s", user_prompt)
    log.info("final_answer_raw:\n%s", text)

    if reflection:
        log.info("reflection:\n%s", reflection)

    if not tool_trace:
        return

    normalized = normalize_tool_trace_for_log(tool_trace)
    try:
        log.info(
            "tool_trace_json:\n%s",
            json.dumps(normalized, ensure_ascii=False, indent=2),
        )
    except Exception as e:
        log.warning("failed to serialize tool_trace_json: %s", e)

    for entry in normalized:
        name = entry.get("name")
        arguments = entry.get("arguments") or {}
        output = entry.get("output") or {}
        if isinstance(arguments, dict):
            command = arguments.get("command")
        else:
            command = None
        if isinstance(output, dict):
            exit_code = output.get("exit_code")
            stdout = output.get("stdout") or ""
            stderr = output.get("stderr") or ""
        else:
            exit_code = None
            stdout = ""
            stderr = ""

        if stdout:
            stdout_snippet = stdout.replace("\n", "\\n")[:200]
        else:
            stdout_snippet = ""
        if stderr:
            stderr_snippet = stderr.replace("\n", "\\n")[:200]
        else:
            stderr_snippet = ""

        log.info(
            "tool_call name=%s exit_code=%s command=%s stdout_snippet=%s stderr_snippet=%s",
            name,
            exit_code,
            command,
            stdout_snippet,
            stderr_snippet,
        )

# ---------------------------------------------------------------------------
# Client factory
# ---------------------------------------------------------------------------

def get_client() -> OpenAI:
    api_key = os.environ.get("LITELLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
    base_url = os.environ.get("LITELLM_BASE_URL")
    if not api_key:
        raise RuntimeError("Missing API key")
    return OpenAI(api_key=api_key, base_url=base_url)


# ---------------------------------------------------------------------------
# Core agent runner
# ---------------------------------------------------------------------------

def run_agent(
    agent_name: str,
    system_prompt: str,
    user_prompt: str,
    model: Optional[str] = None,
    max_tool_loops: int = 5,
    temperature: float = 1.0,
    reflect: bool = False, #optional self-reflection
    log_to_file: bool = False,
) -> Dict[str, Any]:
    client = get_client()
    run_id = str(uuid.uuid4())
    mdl = model or os.environ.get("LLM_MODEL", "gpt-4-turbo")

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    tool_trace: List[Dict[str, Any]] = []
    iteration = 0

    while True:
        iteration += 1
        resp = client.chat.completions.create(
            model=mdl,
            messages=messages,
            tools=TOOL_DEFINITIONS,
            tool_choice="auto",
            temperature=temperature,
        )
        choice = resp.choices[0]
        msg = choice.message
        finish = choice.finish_reason

        # -------------------------
        # Handle Tool Calls
        # -------------------------
        if msg.tool_calls:
            messages.append({
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in msg.tool_calls
                ],
            })
            for call in msg.tool_calls:
                tool_name, tool_output = execute_tool(
                    call.function.name,
                    call.function.arguments or "{}"
                )
                tool_trace.append({
                    "name": tool_name,
                    "arguments": call.function.arguments or "{}",
                    "output": tool_output,
                })
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "name": tool_name,
                    "content": tool_output,
                })
            if iteration >= max_tool_loops:
                messages.append({
                    "role": "system",
                    "content": "Tool iteration limit reached. Provide your best final answer.",
                })
            continue

        # -------------------------
        # Final answer + Reflection
        # -------------------------
        if finish in ("stop", "length", "content_filter"):
            final_text = msg.content or ""

            if reflect:
                reflect_prompt = (
                    "You are now reflecting on your own reasoning. "
                    "Assess whether your previous answer is fully correct, "
                    "consistent, and complete. "
                    "If improvement is needed, rewrite it. "
                    "Return JSON with keys: reflection, revised_answer."
                )
                reflection_msgs = [
                    {"role": "system", "content": reflect_prompt},
                    {"role": "user", "content": f"Original answer:\n{final_text}"},
                ]
                ref_resp = client.chat.completions.create(
                    model=mdl,
                    messages=reflection_msgs,
                    temperature=0.3,
                )
                reflection_raw = ref_resp.choices[0].message.content
                reflection_text = None
                revised_text = final_text

                try:
                    data = json.loads(reflection_raw)
                    reflection_text = data.get("reflection")
                    revised_text = data.get("revised_answer", final_text)
                except Exception:
                    reflection_text = reflection_raw

                response = {
                    "run_id": run_id,
                    "agent": agent_name,
                    "model": mdl,
                    "text": revised_text,
                    "reflection": reflection_text,
                    "tool_trace": tool_trace,
                    "messages": messages,
                }
                if log_to_file:
                    log_agent_run(
                        agent_name=agent_name,
                        run_id=run_id,
                        model=mdl,
                        reflect=reflect,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        response=response,
                    )
                return response

            response = {
                "run_id": run_id,
                "agent": agent_name,
                "model": mdl,
                "text": final_text,
                "tool_trace": tool_trace,
                "messages": messages,
            }
            if log_to_file:
                log_agent_run(
                    agent_name=agent_name,
                    run_id=run_id,
                    model=mdl,
                    reflect=reflect,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    response=response,
                )
            return response