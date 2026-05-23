import os
import re
import json
import uuid
import argparse
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set

try:
    from ma_openai.wrapper import run_agent
except Exception:
    from wrapper import run_agent

try:
    from ma_rag import retrieve
except Exception as e:
    raise RuntimeError(f"Failed to import ma_rag.retrieve: {e}")

OUT_DIR = os.environ.get("MA_OUT_DIR", "out")
LOG_DIR = os.environ.get("MA_LOG_DIR", "logs")
PLAN_PATH = os.path.join(OUT_DIR, "agent_planning_plan.json")
QUERY_PATH = os.path.join(OUT_DIR, "agent_planning_query.json")
OUTPUT_PATH = os.path.join(OUT_DIR, "agent_retrieval_parameters.json")
RETRIEVAL_LOG = os.path.join(LOG_DIR, "retrieval.log")


def ensure_dirs() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)


def read_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str, data: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def append_log(header: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(RETRIEVAL_LOG), exist_ok=True)
    with open(RETRIEVAL_LOG, "a", encoding="utf-8") as f:
        f.write(f"\n=== {header} ===\n")
        if isinstance(payload, str):
            f.write(payload + "\n")
        else:
            f.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def safe_load_plan() -> Dict[str, Any]:
    if os.path.exists(PLAN_PATH):
        return read_json(PLAN_PATH)
    fallback = "/mnt/data/agent_planning_plan.json"
    if os.path.exists(fallback):
        return read_json(fallback)
    raise FileNotFoundError(
        f"No agent_planning_plan.json found. Expected at '{PLAN_PATH}' or '{fallback}'."
    )


def safe_load_queries() -> Dict[str, Any]:
    if os.path.exists(QUERY_PATH):
        return read_json(QUERY_PATH)
    fallback = "/mnt/data/agent_planning_query.json"
    if os.path.exists(fallback):
        return read_json(fallback)
    raise FileNotFoundError(
        f"No agent_planning_query.json found. Expected at '{QUERY_PATH}' or '{fallback}'."
    )


def split_param_name(name: str) -> List[str]:
    tokens: List[str] = []
    for part in re.split(r"[_\-]+", name):
        for piece in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+", part):
            tokens.append(piece.lower())
    return tokens


def build_param_keywords(name: str) -> List[str]:
    keywords: List[str] = []
    lower = name.lower()
    if lower:
        keywords.append(lower)
    for token in split_param_name(name):
        if token not in keywords:
            keywords.append(token)
    return keywords


def tokenize(text: str) -> List[str]:
    return [t.lower() for t in re.findall(r"[A-Za-z0-9]+", text)]


def collect_parameters(plan: Dict[str, Any]) -> List[Dict[str, Any]]:
    result: List[Dict[str, Any]] = []
    params = plan.get("parameters") or {}
    for category in ("critical", "recommended"):
        for entry in params.get(category, []):
            name = entry.get("name")
            if not name:
                continue
            result.append(
                {
                    "name": name,
                    "category": category,
                    "plan_entry": entry,
                    "keywords": build_param_keywords(name),
                }
            )
    return result


def map_queries_to_parameters(
    parameters: List[Dict[str, Any]],
    queries_obj: Dict[str, Any],
) -> Dict[str, List[Dict[str, Any]]]:
    mapping: Dict[str, List[Dict[str, Any]]] = {p["name"]: [] for p in parameters}
    for q in queries_obj.get("queries", []):
        q_text = q.get("q", "") or ""
        tags = " ".join(q.get("tags") or [])
        must_have = " ".join(q.get("must_have") or [])
        nice_to_have = " ".join(q.get("nice_to_have") or [])
        combined = " ".join([q_text, tags, must_have, nice_to_have])
        terms = set(tokenize(combined))
        if not terms:
            continue
        for p in parameters:
            key_terms = set(p.get("keywords") or [])
            if not key_terms:
                continue
            if key_terms & terms:
                mapping[p["name"]].append(q)
    return mapping


def flatten_retrieve_result(raw: Dict[str, Any]) -> List[Dict[str, Any]]:
    documents = raw.get("documents") or []
    metadatas = raw.get("metadatas") or []
    distances = raw.get("distances") or []

    chunks: List[Dict[str, Any]] = []
    for i, doc_group in enumerate(documents):
        meta_group = metadatas[i] if i < len(metadatas) else []
        dist_group = distances[i] if i < len(distances) else []
        for j, text in enumerate(doc_group):
            meta = meta_group[j] if j < len(meta_group) else {}
            dist = dist_group[j] if j < len(dist_group) else None
            chunks.append(
                {
                    "text": text,
                    "metadata": meta,
                    "distance": dist,
                }
            )
    return chunks


def build_debug_snapshot(
    param_name: str,
    query_text: str,
    raw: Dict[str, Any],
    chunks: List[Dict[str, Any]],
    n_results_per_query: int,
) -> Dict[str, Any]:
    documents = raw.get("documents") or []
    metadatas = raw.get("metadatas") or []
    distances = raw.get("distances") or []
    sample_texts: List[str] = []
    for group in documents:
        for t in group:
            s = (t or "").strip()
            if not s:
                continue
            if len(s) > 800:
                s = s[:800] + "..."
            sample_texts.append(s)
            if len(sample_texts) >= n_results_per_query:
                break
        if len(sample_texts) >= n_results_per_query:
            break
    return {
        "parameter": param_name,
        "query": query_text,
        "n_results_requested": n_results_per_query,
        "raw_shapes": {
            "documents_groups": len(documents),
            "metadatas_groups": len(metadatas),
            "distances_groups": len(distances),
        },
        "chunk_count_after_flatten": len(chunks),
        "sample_texts": sample_texts,
    }


def retrieve_for_parameter(
    param_name: str,
    queries: List[Dict[str, Any]],
    target: Optional[str],
    n_results_per_query: int,
) -> List[Dict[str, Any]]:
    all_chunks: List[Dict[str, Any]] = []
    seen: Set[str] = set()

    for q in queries:
        q_text = q.get("q", "") or ""
        if not q_text:
            continue

        raw = retrieve(
            query=q_text,
            n_results=n_results_per_query,
            software=target,
        )
        chunks = flatten_retrieve_result(raw)

        debug_snapshot = build_debug_snapshot(
            param_name=param_name,
            query_text=q_text,
            raw=raw,
            chunks=chunks,
            n_results_per_query=n_results_per_query,
        )
        append_log("DB_RESULT", debug_snapshot)

        for c in chunks:
            text = (c.get("text") or "").strip()
            if not text:
                continue
            if text in seen:
                continue
            seen.add(text)
            all_chunks.append(c)

    return all_chunks


def extract_json_block(text: str) -> str:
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
        t = t[first : last + 1]
    return t.strip()


def build_system_prompt() -> str:
    return (
        "You are a technical writer for system administrators. "
        "Your task is to summarise documentation about one configuration parameter. "
        "Always answer in JSON only, without Markdown or code fences. "
        "Use this JSON schema exactly:\n"
        "{\n"
        "  \"name\": \"string\",\n"
        "  \"category\": \"critical\" | \"recommended\" | \"other\",\n"
        "  \"summary\": \"string\",\n"
        "  \"guidance\": \"string\",\n"
        "  \"risks\": [\"string\"],\n"
        "  \"confidence\": \"high\" | \"medium\" | \"low\"\n"
        "}\n"
        "Focus on performance, robustness and, if visible, energy efficiency aspects. "
        "If there is little or no documentation, still provide a short description based on your general knowledge "
        "and set confidence to \"low\"."
    )


def build_user_prompt_for_parameter(
    parameter: Dict[str, Any],
    chunks: List[Dict[str, Any]],
    target: str,
    goal_profile: str,
) -> str:
    parts: List[str] = []

    parts.append(
        "Parameter context:\n"
        f"name: {parameter.get('name')}\n"
        f"category: {parameter.get('category')}\n"
        f"target: {target}\n"
        f"goal_profile: {goal_profile}\n"
        f"plan_entry: {json.dumps(parameter.get('plan_entry') or {}, ensure_ascii=False)}"
    )

    if chunks:
        parts.append("Retrieved documentation snippets:")
        for idx, c in enumerate(chunks):
            snippet = (c.get("text") or "").strip()
            if len(snippet) > 800:
                snippet = snippet[:800] + "..."
            meta = c.get("metadata") or {}
            meta_str = json.dumps(meta, ensure_ascii=False) if meta else ""
            parts.append(f"\nSnippet {idx + 1}:\n{snippet}")
            if meta_str:
                parts.append(f"Metadata {idx + 1}:\n{meta_str}")
    else:
        parts.append(
            "No documentation snippets were retrieved from the vector store for this parameter."
        )

    parts.append(
        "Based on the context and snippets, produce one JSON object following the schema. "
        "Do not include explanations, only the JSON object."
    )

    return "\n\n".join(parts)


def summarise_parameter(
    parameter: Dict[str, Any],
    chunks: List[Dict[str, Any]],
    target: str,
    goal_profile: str,
    temperature: float,
) -> Dict[str, Any]:
    system_prompt = build_system_prompt()
    user_prompt = build_user_prompt_for_parameter(
        parameter=parameter,
        chunks=chunks,
        target=target,
        goal_profile=goal_profile,
    )

    res = run_agent(
        agent_name="retrieval",
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=temperature,
        reflect=False,
    )
    raw = res.get("text") or ""
    cleaned = extract_json_block(raw)

    try:
        parsed = json.loads(cleaned)
    except Exception:
        parsed = {
            "name": parameter.get("name"),
            "category": parameter.get("category") or "other",
            "summary": raw.strip(),
            "guidance": "",
            "risks": [],
            "confidence": "low",
        }

    if not isinstance(parsed, dict):
        parsed = {
            "name": parameter.get("name"),
            "category": parameter.get("category") or "other",
            "summary": str(parsed),
            "guidance": "",
            "risks": [],
            "confidence": "low",
        }

    if not parsed.get("name"):
        parsed["name"] = parameter.get("name")
    if not parsed.get("category"):
        parsed["category"] = parameter.get("category") or "other"

    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Retrieval agent that summarises RAG documentation per parameter."
    )
    parser.add_argument("--target", default=None)
    parser.add_argument("--goal-profile", default=None)
    parser.add_argument("--temperature", type=float, default=0.0, help="LLM temperature")
    parser.add_argument("--n-results", type=int, default=3)
    parser.add_argument("--max-chunks-per-parameter", type=int, default=12)
    parser.add_argument("--max-parameters", type=int, default=15,
                        help="Maximum number of parameters to process (0 = unlimited)")
    args = parser.parse_args()

    ensure_dirs()

    plan = safe_load_plan()
    queries_obj = safe_load_queries()

    meta_plan = plan.get("meta") or {}
    meta_queries = queries_obj.get("meta") or {}

    target = (
        args.target
        or meta_plan.get("target")
        or meta_queries.get("target")
        or "unknown"
    )
    goal_profile = (
        args.goal_profile
        or meta_plan.get("goal_profile")
        or meta_queries.get("goal_profile")
        or "high-performance"
    )

    run_id = str(uuid.uuid4())
    timestamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

    parameters = collect_parameters(plan)

    # Limit parameters if --max-parameters is set
    if args.max_parameters > 0 and len(parameters) > args.max_parameters:
        print(f"[retrieval] Limiting parameters from {len(parameters)} to {args.max_parameters} (--max-parameters)")
        parameters = parameters[: args.max_parameters]

    mapping = map_queries_to_parameters(parameters, queries_obj)

    append_log(
        "META",
        {
            "run_id": run_id,
            "timestamp": timestamp,
            "target": target,
            "goal_profile": goal_profile,
            "plan_path": PLAN_PATH,
            "query_path": QUERY_PATH,
            "max_parameters": args.max_parameters,
        },
    )
    append_log("PARAMETERS", parameters)
    append_log("QUERY_MAPPING", mapping)

    total_params = len(parameters)

    result: Dict[str, Any] = {
        "meta": {
            "run_id": run_id,
            "timestamp": timestamp,
            "target": target,
            "goal_profile": goal_profile,
            "plan_path": PLAN_PATH,
            "query_path": QUERY_PATH,
        },
        "parameters": {},
    }

    for idx, p in enumerate(parameters, start=1):
        name = p.get("name")
        if not name:
            continue

        related_queries = mapping.get(name, [])
        print(
            f"[retrieval] ({idx}/{total_params}) Processing parameter '{name}' with {len(related_queries)} queries...",
            flush=True,
        )

        chunks = retrieve_for_parameter(
            param_name=name,
            queries=related_queries,
            target=target,
            n_results_per_query=args.n_results,
        )

        if args.max_chunks_per_parameter > 0 and len(chunks) > args.max_chunks_per_parameter:
            chunks = chunks[: args.max_chunks_per_parameter]

        summary = summarise_parameter(
            parameter=p,
            chunks=chunks,
            target=target,
            goal_profile=goal_profile,
            temperature=args.temperature,
        )

        result["parameters"][name] = {
            "name": name,
            "category": p.get("category"),
            "plan_entry": p.get("plan_entry"),
            "queries": [q.get("q") for q in related_queries],
            "summary": summary,
        }

    write_json(OUTPUT_PATH, result)
    append_log("FINAL_RESULT_PATH", OUTPUT_PATH)
    print(f"[retrieval] Finished. Results written to '{OUTPUT_PATH}'.", flush=True)


if __name__ == "__main__":
    main()