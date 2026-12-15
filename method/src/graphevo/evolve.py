"""Summarize prior rollouts and generate indexed GraphEvo candidate configurations.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from openai import OpenAI

PROMPT_DIR = Path(__file__).resolve().parent / "prompts"


def _read_prompt(name: str) -> str:
    return (PROMPT_DIR / name).read_text(encoding="utf-8")


def _safe_task_name(name: str) -> str:
    if not name or name in {".", ".."} or re.search(r'[<>:"/\\|?*]', name):
        raise ValueError("Task name must be a single safe directory name")
    return name


def collect_source_histories(task_dir: Path, model: str, target_iteration: int,
                             history_count: int = 5) -> list[tuple[str, list[dict]]]:
    """For round 1 use baseline 0..4; later rounds use most recent prior records."""
    model_dir = task_dir / _safe_task_name(model)
    candidates: list[tuple[int, int, Path, str]] = []
    if target_iteration == 1:
        candidates = [
            (0, idx, model_dir / f"agent_history_{idx}.json", f"baseline_{idx}")
            for idx in range(history_count)
        ]
    else:
        for path in model_dir.glob("agent_history_*.json"):
            match = re.fullmatch(r"agent_history_(\d+)\.json", path.name)
            if match:
                idx = int(match.group(1))
                candidates.append((0, idx, path, f"baseline_{idx}"))
        for round_id in range(1, target_iteration):
            folder = model_dir / f"Iteration_{round_id}"
            if not folder.is_dir():
                continue
            for path in folder.glob("agent_history_*.json"):
                match = re.fullmatch(r"agent_history_(\d+)\.json", path.name)
                if match:
                    idx = int(match.group(1))
                    candidates.append((round_id, idx, path, f"Iteration_{round_id}_{idx}"))
        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        candidates = candidates[:history_count]

    histories = []
    for _, _, path, label in candidates:
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"[skip] {path}: {exc}")
            continue
        if isinstance(data, list) and data:
            histories.append((label, data))
    return histories


def format_history(history: list[dict]) -> str:
    lines = []
    for step in history:
        actions = step.get("actions", [])
        if isinstance(actions, str):
            actions = [actions]
        action_text = ", ".join(str(a) for a in actions if a)
        lines.append(
            f"step={step.get('ID', '?')} map={step.get('Map', '?')} "
            f"position=({step.get('X', '?')}, {step.get('Y', '?')}, {step.get('Z', '?')}) "
            f"invalid={step.get('invalidActionCount', 0)} actions=[{action_text}] "
            f"reasoning={step.get('reasoning', '')}"
        )
    return "\n".join(lines)


def _chat(client: OpenAI, model: str, system: str, user: str,
          temperature: float) -> tuple[str, dict[str, int]]:
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
    }
    if not model.lower().startswith("claude"):
        payload["temperature"] = temperature
    response = client.chat.completions.create(**payload)
    content = response.choices[0].message.content or ""
    usage = response.usage
    usage_dict = {
        "input_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
        "output_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
    }
    usage_dict["total_tokens"] = usage_dict["input_tokens"] + usage_dict["output_tokens"]
    return content, usage_dict


def _parse_json_response(text: str) -> dict[str, Any]:
    cleaned = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip(), flags=re.I)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("Model response did not contain a JSON object")
    result = json.loads(cleaned[start:end + 1])
    if not isinstance(result, dict):
        raise ValueError("Expected a JSON object")
    if not isinstance(result.get("strategies", []), list):
        raise ValueError("strategies must be a JSON array")
    if not isinstance(result.get("new_macro_actions", []), list):
        raise ValueError("new_macro_actions must be a JSON array")
    if not isinstance(result.get("visual_enhancements", {}), dict):
        raise ValueError("visual_enhancements must be a JSON object")
    return result


def _write_candidate_files(out_dir: Path, run_index: int, result: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"evolve_results_{run_index}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    strategies = result.get("strategies") or []
    (out_dir / f"strategies_{run_index}.txt").write_text(
        "\n".join(f"{i}. {item}" for i, item in enumerate(strategies, 1)), encoding="utf-8"
    )

    macros = result.get("new_macro_actions") or []
    macro_blocks = []
    for i, item in enumerate(macros, 1):
        if not isinstance(item, dict):
            continue
        name = re.sub(r"[^A-Za-z0-9_]", "", str(item.get("name", "")))
        if not name:
            continue
        if not name.startswith("Action_"):
            name = "Action_" + name
        code = str(item.get("code", "")).replace("\\n", "\n").strip()
        # Program.cs macro loader can only execute the supported Action_* and Task.Delay calls.
        allowed_calls = re.findall(r"await\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(\s*\)\s*;", code)
        allowed_delays = re.findall(r"await\s+Task\.Delay\s*\(\s*([A-Za-z0-9_*+\- ]+)\s*\)\s*;", code)
        supported = {"Action_MoveForward", "Action_MoveBackward", "Action_MoveLeft",
                     "Action_MoveRight", "Action_RotateLeft", "Action_RotateRight", "Action_PressA"}
        if not code or any(call not in supported for call in allowed_calls) or not allowed_calls:
            raise ValueError(f"Macro {name} must contain supported primitive calls only")
        statements = [line.strip() for line in code.splitlines() if line.strip()]
        statement_pattern = r"await\s+(?:Action_[A-Za-z0-9_]+\s*\(\s*\)|Task\.Delay\s*\(\s*[A-Za-z0-9_*+\- ]+\s*\))\s*;"
        wrapper_pattern = r"private\s+static\s+async\s+Task\s+Action_[A-Za-z0-9_]+\s*\(\s*\)\s*\{?"
        log_pattern = r'Console\.WriteLine\("(?:\\.|[^"\\])*"\)\s*;'
        # The original prompt returns complete C# methods; wrappers/log lines are not executed.
        if any(not (re.fullmatch(statement_pattern, line)
                    or re.fullmatch(wrapper_pattern, line)
                    or re.fullmatch(log_pattern, line)
                    or line in {"{", "}"}) for line in statements):
            raise ValueError(f"Unsupported macro statements in {name}")
        if any(not re.fullmatch(r"\d+|(?:MOVE|LOOK|BUTTON)_DURATION_MS(?:\s*[+*\-]\s*\d+)?", d.strip()) for d in allowed_delays):
            continue
        macro_blocks.extend([
            f"[{i}] {name}",
            f"Description: {str(item.get('description', '')).strip()}",
            f"Code:\n{code}",
            "",
        ])
    (out_dir / f"macro_actions_{run_index}.txt").write_text(
        "\n".join(macro_blocks), encoding="utf-8"
    )

    enhancements = result.get("visual_enhancements") or {}
    visual_blocks = []
    for view, operations in enhancements.items():
        visual_blocks.append(f"[{view}]")
        for operation in operations or []:
            if not isinstance(operation, dict):
                continue
            op_name = str(operation.get("operation", ""))
            params = operation.get("parameters") or {}
            if not re.fullmatch(r"[A-Za-z][A-Za-z0-9]*", op_name) or not isinstance(params, dict):
                continue
            param_text = ", ".join(f"{key}={value}" for key, value in params.items())
            visual_blocks.append(f"  - {op_name}({param_text})")
        if not operations:
            visual_blocks.append("  (no enhancement)")
        visual_blocks.append("")
    (out_dir / f"visual_enhancements_{run_index}.txt").write_text(
        "\n".join(visual_blocks), encoding="utf-8"
    )


def run_evolution(args: argparse.Namespace) -> list[Path]:
    task_name = _safe_task_name(args.task_name)
    if args.iteration < 1:
        raise ValueError("iteration must be >= 1")
    if args.runs < 1 or args.history_count < 1:
        raise ValueError("runs and history-count must be >= 1")

    api_key = os.environ.get("GRAPH_EVO_API_KEY")
    base_url = os.environ.get("GRAPH_EVO_BASE_URL")
    model = args.model or os.environ.get("GRAPH_EVO_MODEL")
    if not api_key or not base_url or not model:
        raise RuntimeError("Set GRAPH_EVO_API_KEY, GRAPH_EVO_BASE_URL, and GRAPH_EVO_MODEL")

    _safe_task_name(args.source_model)
    _safe_task_name(args.target_model)
    task_dir = Path(args.log_dir) / task_name
    out_dir = task_dir / args.target_model / f"Iteration_{args.iteration}"
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty; refusing to overwrite: {out_dir}")
    histories = collect_source_histories(task_dir, args.source_model, args.iteration, args.history_count)
    if not histories:
        raise FileNotFoundError(f"No source histories found under {task_dir / args.source_model}")
    from openai import OpenAI
    client = OpenAI(api_key=api_key, base_url=base_url)
    summary_template = _read_prompt("rollout_summary.txt")
    evolve_template = _read_prompt("evolve_candidates.txt")

    summaries = []
    token_totals = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    for label, history in histories:
        user = summary_template.format(
            task=args.task_description,
            result=json.dumps({
                "success": any(step.get("TaskSuccess", 0) == 1 for step in history),
                "steps": len(history),
            }, ensure_ascii=False),
            trajectory=format_history(history),
        )
        content, usage = _chat(client, model, "You are an expert AI behavior analyst.", user, 0.1)
        summaries.append({"label": label, "summary": content, "steps": len(history), **usage})
        for k in token_totals:
            token_totals[k] += usage[k]

    out_dir = task_dir / args.target_model / f"Iteration_{args.iteration}"
    written = []
    for run_index in range(1, args.runs + 1):
        current_user = evolve_template.format(
            task=args.task_description,
            current_actions=args.current_actions,
            trajectories="".join(
                f"\n--- Rollout {i} Summary ---\n{record['summary']}\n"
                for i, record in enumerate(summaries)
            ),
        )
        response, usage = _chat(client, model, "You are a master strategy optimizer for a game agent.", current_user, 0.2)
        result = _parse_json_response(response)
        result.update({
            "task_name": task_name,
            "task_description": args.task_description,
            "source_model": args.source_model,
            "target_model": args.target_model,
            "source_iteration": "baseline_and_prior_rounds",
            "output_iteration": f"Iteration_{args.iteration}",
            "run_index": run_index,
            "rollout_summaries": summaries,
            "summary_token_totals": token_totals,
            "evolve_usage": usage,
        })
        _write_candidate_files(out_dir, run_index, result)
        written.extend(out_dir / name for name in (
            f"evolve_results_{run_index}.json", f"strategies_{run_index}.txt",
            f"macro_actions_{run_index}.txt", f"visual_enhancements_{run_index}.txt",
        ))
        print(f"saved candidate run {run_index}/{args.runs}: {out_dir}")
    return written


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-dir", default="Log")
    parser.add_argument("--task-name", required=True, help="Task folder name, e.g. Task_1")
    parser.add_argument("--task-description", required=True, help="Task-specific instruction; deliberately not bundled")
    parser.add_argument("--source-model", required=True, help="Model folder containing rollout histories")
    parser.add_argument("--target-model", required=True, help="Model folder where candidate files are written")
    parser.add_argument("--iteration", type=int, required=True, help="Target iteration number")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--history-count", type=int, default=5)
    parser.add_argument("--current-actions", default="MoveForward, MoveBackward, MoveLeft, MoveRight, RotateLeft, RotateRight, PressA")
    parser.add_argument("--model", default=None, help="API model ID (defaults to GRAPH_EVO_MODEL)")
    return parser


def main() -> None:
    run_evolution(build_parser().parse_args())


if __name__ == "__main__":
    main()
