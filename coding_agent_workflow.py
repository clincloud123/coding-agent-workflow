#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Coding Agent Workflow

A single-file, runnable Python implementation of a multi-agent coding workflow
built on the OpenAI API. It can:

1. Read a requirement document.
2. Split it into development tasks.
3. Generate or refactor code.
4. Run static checks and unit tests.
5. Ask a review agent to inspect the implementation.
6. Auto-fix issues using test logs, static scan results, and review feedback.
7. Generate README and API documentation.

Install:
    pip install openai

Optional, for better local checks:
    pip install ruff pytest

Environment:
    export OPENAI_API_KEY="your_api_key"

Example:
    python coding_agent_workflow.py --requirements requirements.md --workspace ./agent_workspace
    python coding_agent_workflow.py --requirements requirements.md --workspace ./agent_workspace --model gpt-4.1-mini
    python coding_agent_workflow.py --demo --workspace ./agent_workspace
"""

from __future__ import annotations

import argparse
import json
import os
import py_compile
import shutil
import subprocess
import sys
import textwrap
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from openai import OpenAI
except ImportError as exc:
    raise SystemExit(
        "Missing dependency: openai\n"
        "Install it with: pip install openai\n"
    ) from exc


DEFAULT_MODEL = "gpt-4.1-mini"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def safe_join(root: Path, relative_path: str) -> Path:
    clean = Path(relative_path)
    if clean.is_absolute() or ".." in clean.parts:
        raise ValueError(f"Unsafe path from model: {relative_path}")
    return root / clean


def extract_text(response: Any) -> str:
    text = getattr(response, "output_text", None)
    if text:
        return text
    chunks: List[str] = []
    for item in getattr(response, "output", []) or []:
        for content in getattr(item, "content", []) or []:
            value = getattr(content, "text", None)
            if value:
                chunks.append(value)
    return "\n".join(chunks).strip()


def strip_code_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return text


def parse_json_response(text: str) -> Dict[str, Any]:
    raw = strip_code_fences(text)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        start = raw.find("{")
        end = raw.rfind("}")
        if start >= 0 and end > start:
            return json.loads(raw[start : end + 1])
        raise


@dataclass
class AgentResult:
    name: str
    ok: bool
    payload: Dict[str, Any]
    raw_text: str = ""


@dataclass
class CommandResult:
    command: str
    ok: bool
    returncode: int
    stdout: str
    stderr: str


@dataclass
class WorkflowConfig:
    model: str = DEFAULT_MODEL
    max_fix_rounds: int = 3
    temperature: float = 0.2


@dataclass
class WorkflowState:
    requirement_text: str
    workspace: Path
    generated_files: List[str] = field(default_factory=list)
    task_plan: Dict[str, Any] = field(default_factory=dict)
    review_report: Dict[str, Any] = field(default_factory=dict)
    command_results: List[CommandResult] = field(default_factory=list)


class OpenAIAgent:
    def __init__(self, name: str, instructions: str, model: str, temperature: float = 0.2) -> None:
        self.name = name
        self.instructions = instructions
        self.model = model
        self.temperature = temperature
        self.client = OpenAI()

    def run_json(self, prompt: str) -> AgentResult:
        response = self.client.responses.create(
            model=self.model,
            instructions=self.instructions,
            input=prompt,
            temperature=self.temperature,
        )
        raw = extract_text(response)
        payload = parse_json_response(raw)
        return AgentResult(name=self.name, ok=True, payload=payload, raw_text=raw)


class CodingAgentWorkflow:
    def __init__(self, config: WorkflowConfig) -> None:
        self.config = config
        common_guardrails = (
            "Return only valid JSON. Do not reveal hidden chain-of-thought. "
            "Use concise rationales, task lists, diffs, and structured reports instead. "
            "Generate production-quality Python code with tests when possible."
        )

        self.requirement_agent = OpenAIAgent(
            "Requirement Agent",
            common_guardrails
            + "\nYou parse requirement documents into executable development tasks, "
              "acceptance criteria, file plans, and test strategy.",
            config.model,
            config.temperature,
        )
        self.coding_agent = OpenAIAgent(
            "Coding Agent",
            common_guardrails
            + "\nYou generate or refactor code. Return files as a JSON object where each "
              "file has a relative path and full content.",
            config.model,
            config.temperature,
        )
        self.review_agent = OpenAIAgent(
            "Review Agent",
            common_guardrails
            + "\nYou perform code review for correctness, security, maintainability, "
              "testability, and documentation quality.",
            config.model,
            config.temperature,
        )
        self.docs_agent = OpenAIAgent(
            "Docs Agent",
            common_guardrails
            + "\nYou generate clear README and API documentation from code and task context.",
            config.model,
            config.temperature,
        )

    def run(self, requirement_text: str, workspace: Path) -> WorkflowState:
        workspace.mkdir(parents=True, exist_ok=True)
        state = WorkflowState(requirement_text=requirement_text, workspace=workspace)
        self._write_log(state, "workflow_started", {"workspace": str(workspace)})

        state.task_plan = self._analyze_requirements(requirement_text)
        self._write_log(state, "requirements_analyzed", state.task_plan)

        code_payload = self._generate_code(requirement_text, state.task_plan)
        self._apply_files(state, code_payload.get("files", []))
        self._write_log(state, "code_generated", {"files": state.generated_files})

        for round_index in range(1, self.config.max_fix_rounds + 1):
            print(f"\n=== Verification round {round_index} ===")
            checks = self._run_checks(state)
            state.command_results.extend(checks)

            review = self._review_code(state, checks)
            state.review_report = review
            self._write_log(state, f"review_round_{round_index}", review)

            if self._checks_passed(checks) and not review.get("blocking_issues"):
                print("All checks passed and no blocking review issues remain.")
                break

            print("Issues found. Asking Coding Agent for a fix...")
            fix_payload = self._fix_code(state, checks, review)
            self._apply_files(state, fix_payload.get("files", []))
            self._write_log(state, f"fix_round_{round_index}", {"files": state.generated_files})
        else:
            print("Reached maximum fix rounds. Final output may still need manual review.")

        docs_payload = self._generate_docs(state)
        self._apply_files(state, docs_payload.get("files", []))
        self._write_summary(state)
        self._write_log(state, "workflow_finished", {"files": state.generated_files})
        return state

    def _analyze_requirements(self, requirement_text: str) -> Dict[str, Any]:
        prompt = f"""
Parse the requirement document into a software delivery plan.

Requirement document:
{requirement_text}

Return JSON with:
{{
  "summary": "...",
  "agents": ["Requirement Agent", "Coding Agent", "Review Agent", "Test Agent", "Docs Agent"],
  "tasks": [
    {{"id": "T1", "title": "...", "description": "...", "acceptance_criteria": ["..."]}}
  ],
  "file_plan": [
    {{"path": "src/...", "purpose": "..."}},
    {{"path": "tests/...", "purpose": "..."}}
  ],
  "test_strategy": ["..."],
  "static_scan_strategy": ["..."],
  "ci_hooks": ["pre-commit", "pytest", "ruff"]
}}
"""
        return self.requirement_agent.run_json(prompt).payload

    def _generate_code(self, requirement_text: str, task_plan: Dict[str, Any]) -> Dict[str, Any]:
        prompt = f"""
Generate a runnable Python project for the following requirement and plan.

Requirement:
{requirement_text}

Plan:
{json.dumps(task_plan, ensure_ascii=False, indent=2)}

Constraints:
- Create a minimal but real implementation.
- Include tests.
- Avoid external dependencies except openai for API calls.
- The generated project should run with:
  python -m pytest
  or fallback:
  python -m unittest discover
- Include type hints and docstrings.
- Implement safe command execution for local tests and static scans.
- Do not expose hidden chain-of-thought; use structured logs and summaries.

Return JSON:
{{
  "files": [
    {{"path": "src/agent_workflow/__init__.py", "content": "..."}},
    {{"path": "src/agent_workflow/core.py", "content": "..."}},
    {{"path": "tests/test_core.py", "content": "..."}},
    {{"path": "requirements.txt", "content": "..."}},
    {{"path": ".gitignore", "content": "..."}}
  ]
}}
"""
        return self.coding_agent.run_json(prompt).payload

    def _review_code(self, state: WorkflowState, checks: List[CommandResult]) -> Dict[str, Any]:
        code_snapshot = self._snapshot_files(state.workspace)
        prompt = f"""
Review the current codebase.

Task plan:
{json.dumps(state.task_plan, ensure_ascii=False, indent=2)}

Command results:
{json.dumps([r.__dict__ for r in checks], ensure_ascii=False, indent=2)}

Files:
{json.dumps(code_snapshot, ensure_ascii=False, indent=2)}

Return JSON:
{{
  "summary": "...",
  "blocking_issues": [
    {{"file": "...", "severity": "high", "issue": "...", "suggested_fix": "..."}}
  ],
  "non_blocking_issues": [
    {{"file": "...", "severity": "medium", "issue": "...", "suggested_fix": "..."}}
  ],
  "positive_notes": ["..."]
}}
"""
        return self.review_agent.run_json(prompt).payload

    def _fix_code(
        self,
        state: WorkflowState,
        checks: List[CommandResult],
        review: Dict[str, Any],
    ) -> Dict[str, Any]:
        code_snapshot = self._snapshot_files(state.workspace)
        prompt = f"""
Fix the current codebase based on test logs, static scan results, and review feedback.

Return complete replacement files only for files that need changes.

Task plan:
{json.dumps(state.task_plan, ensure_ascii=False, indent=2)}

Command results:
{json.dumps([r.__dict__ for r in checks], ensure_ascii=False, indent=2)}

Review:
{json.dumps(review, ensure_ascii=False, indent=2)}

Current files:
{json.dumps(code_snapshot, ensure_ascii=False, indent=2)}

Return JSON:
{{
  "files": [
    {{"path": "relative/path.py", "content": "full replacement content"}}
  ]
}}
"""
        return self.coding_agent.run_json(prompt).payload

    def _generate_docs(self, state: WorkflowState) -> Dict[str, Any]:
        code_snapshot = self._snapshot_files(state.workspace)
        prompt = f"""
Generate README and API documentation for this project.

Task plan:
{json.dumps(state.task_plan, ensure_ascii=False, indent=2)}

Review report:
{json.dumps(state.review_report, ensure_ascii=False, indent=2)}

Files:
{json.dumps(code_snapshot, ensure_ascii=False, indent=2)}

Return JSON:
{{
  "files": [
    {{"path": "README.md", "content": "..."}},
    {{"path": "docs/API.md", "content": "..."}}
  ]
}}
"""
        return self.docs_agent.run_json(prompt).payload

    def _apply_files(self, state: WorkflowState, files: List[Dict[str, str]]) -> None:
        for item in files:
            relative_path = item.get("path")
            content = item.get("content", "")
            if not relative_path:
                continue
            destination = safe_join(state.workspace, relative_path)
            write_text(destination, content)
            if relative_path not in state.generated_files:
                state.generated_files.append(relative_path)

    def _run_checks(self, state: WorkflowState) -> List[CommandResult]:
        checks: List[CommandResult] = []

        python_files = [
            p for p in state.workspace.rglob("*.py")
            if ".venv" not in p.parts and "__pycache__" not in p.parts
        ]
        for path in python_files:
            try:
                py_compile.compile(str(path), doraise=True)
                checks.append(CommandResult(f"py_compile {path.relative_to(state.workspace)}", True, 0, "ok", ""))
            except py_compile.PyCompileError as exc:
                checks.append(CommandResult(f"py_compile {path.relative_to(state.workspace)}", False, 1, "", str(exc)))

        if shutil.which("ruff"):
            checks.append(self._run_command(state.workspace, ["ruff", "check", "."]))
        else:
            checks.append(CommandResult("ruff check .", True, 0, "ruff not installed; skipped", ""))

        if shutil.which("pytest"):
            checks.append(self._run_command(state.workspace, [sys.executable, "-m", "pytest", "-q"]))
        else:
            checks.append(self._run_command(state.workspace, [sys.executable, "-m", "unittest", "discover", "-v"]))

        return checks

    def _run_command(self, cwd: Path, command: List[str]) -> CommandResult:
        try:
            proc = subprocess.run(
                command,
                cwd=str(cwd),
                text=True,
                capture_output=True,
                timeout=60,
                check=False,
            )
            return CommandResult(
                command=" ".join(command),
                ok=proc.returncode == 0,
                returncode=proc.returncode,
                stdout=proc.stdout[-6000:],
                stderr=proc.stderr[-6000:],
            )
        except Exception as exc:
            return CommandResult(
                command=" ".join(command),
                ok=False,
                returncode=1,
                stdout="",
                stderr=repr(exc),
            )

    def _checks_passed(self, checks: List[CommandResult]) -> bool:
        return all(result.ok for result in checks)

    def _snapshot_files(self, workspace: Path) -> Dict[str, str]:
        snapshot: Dict[str, str] = {}
        skip_dirs = {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache"}
        for path in sorted(workspace.rglob("*")):
            if path.is_dir() or any(part in skip_dirs for part in path.parts):
                continue
            if path.stat().st_size > 120_000:
                continue
            try:
                snapshot[str(path.relative_to(workspace))] = read_text(path)
            except UnicodeDecodeError:
                continue
        return snapshot

    def _write_log(self, state: WorkflowState, event: str, payload: Dict[str, Any]) -> None:
        log_path = state.workspace / ".agent_logs" / "workflow.jsonl"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        record = {"time": now_iso(), "event": event, "payload": payload}
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _write_summary(self, state: WorkflowState) -> None:
        summary = {
            "time": now_iso(),
            "workspace": str(state.workspace),
            "files": state.generated_files,
            "task_plan": state.task_plan,
            "review_report": state.review_report,
            "commands": [result.__dict__ for result in state.command_results],
        }
        write_text(
            state.workspace / "workflow_summary.json",
            json.dumps(summary, ensure_ascii=False, indent=2),
        )


DEMO_REQUIREMENTS = """
Build a small Python package named todo_service.

Features:
- Add todo items with title and optional description.
- Mark todos as completed.
- List all todos.
- Persist todos to a JSON file.
- Provide unit tests for core behavior.
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a multi-agent coding workflow with the OpenAI API.")
    parser.add_argument("--requirements", type=str, help="Path to a requirement document.")
    parser.add_argument("--workspace", type=str, default="./agent_workspace", help="Output workspace directory.")
    parser.add_argument("--model", type=str, default=os.getenv("OPENAI_MODEL", DEFAULT_MODEL), help="OpenAI model name.")
    parser.add_argument("--max-fix-rounds", type=int, default=3, help="Maximum automatic fix rounds.")
    parser.add_argument("--demo", action="store_true", help="Run with a built-in demo requirement.")
    parser.add_argument("--clean", action="store_true", help="Delete the workspace before running.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        print("OPENAI_API_KEY is not set.", file=sys.stderr)
        return 2

    workspace = Path(args.workspace).resolve()
    if args.clean and workspace.exists():
        shutil.rmtree(workspace)

    if args.demo:
        requirement_text = DEMO_REQUIREMENTS
    elif args.requirements:
        requirement_text = read_text(Path(args.requirements))
    else:
        print("Please provide --requirements requirements.md or use --demo.", file=sys.stderr)
        return 2

    config = WorkflowConfig(model=args.model, max_fix_rounds=args.max_fix_rounds)
    workflow = CodingAgentWorkflow(config)
    state = workflow.run(requirement_text=requirement_text, workspace=workspace)

    print("\n=== Workflow complete ===")
    print(f"Workspace: {state.workspace}")
    print("Generated files:")
    for relative_path in state.generated_files:
        print(f"  - {relative_path}")
    print("\nNext steps:")
    print(f"  cd {state.workspace}")
    print("  python -m unittest discover -v")
    print("  # or, if installed: python -m pytest -q")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
