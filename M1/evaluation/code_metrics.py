"""Python-specific syntactic, structural, repetition, and functional checks for M1."""

from __future__ import annotations

import ast
import io
import subprocess
import sys
import tokenize
from dataclasses import dataclass


@dataclass
class CodeCheckResult:
    syntax_valid: bool
    syntax_error: str | None
    indentation_valid: bool
    indentation_issue: str | None
    brackets_balanced: bool
    repetition_score: float
    max_repeated_lines: int


def check_python_syntax(code: str) -> tuple[bool, str | None]:
    """Validate Python syntax using ast.parse() (does NOT imply functional correctness)."""
    try:
        ast.parse(code)
        return True, None
    except SyntaxError as exc:
        return False, f"{type(exc).__name__}: {exc.msg} (line {exc.lineno})"


def check_indentation(code: str) -> tuple[bool, str | None]:
    """Check Python indentation rules and mixed tab/space consistency."""
    has_tab_indent = False
    has_space_indent = False
    for line in code.splitlines():
        if not line.strip():
            continue
        leading = line[: len(line) - len(line.lstrip(" \t"))]
        if "\t" in leading and " " in leading:
            return False, "Mixed tabs and spaces on same indentation line"
        if "\t" in leading:
            has_tab_indent = True
        if " " in leading:
            has_space_indent = True
    if has_tab_indent and has_space_indent:
        return False, "Mixed tab and space indentation across file"

    try:
        for _ in tokenize.generate_tokens(io.StringIO(code).readline):
            pass
        return True, None
    except (IndentationError, tokenize.TokenError) as exc:
        return False, f"{type(exc).__name__}: {exc}"


def check_bracket_balance(code: str) -> bool:
    """Check balanced (), [], {} outside comments and string literals."""
    pairs = {"(": ")", "[": "]", "{": "}"}
    closing = {")": "(", "]": "[", "}": "{"}
    stack: list[str] = []

    try:
        for tok in tokenize.generate_tokens(io.StringIO(code).readline):
            if tok.type == tokenize.OP:
                if tok.string in pairs:
                    stack.append(tok.string)
                elif tok.string in closing:
                    if not stack or stack[-1] != closing[tok.string]:
                        return False
                    stack.pop()
        return len(stack) == 0
    except tokenize.TokenError:
        return False


def compute_repetition_metrics(code: str, ngram_size: int = 4) -> tuple[float, int]:
    """Compute token/word n-gram repeat fraction [0, 1] and max consecutive identical lines."""
    lines = [ln.rstrip() for ln in code.splitlines() if ln.strip()]
    max_consec = 0
    cur_consec = 0
    prev_line: str | None = None
    for ln in lines:
        if ln == prev_line:
            cur_consec += 1
        else:
            cur_consec = 1
            prev_line = ln
        max_consec = max(max_consec, cur_consec)

    words = code.split()
    if len(words) < ngram_size:
        return 0.0, max_consec
    ngrams = [tuple(words[i : i + ngram_size]) for i in range(len(words) - ngram_size + 1)]
    unique_count = len(set(ngrams))
    repeat_fraction = 1.0 - (float(unique_count) / float(len(ngrams)))
    return repeat_fraction, max_consec


def inspect_python_code(code: str) -> CodeCheckResult:
    syntax_ok, syntax_err = check_python_syntax(code)
    indent_ok, indent_err = check_indentation(code)
    brackets_ok = check_bracket_balance(code)
    rep_score, max_rep_lines = compute_repetition_metrics(code)
    return CodeCheckResult(
        syntax_valid=syntax_ok,
        syntax_error=syntax_err,
        indentation_valid=indent_ok,
        indentation_issue=indent_err,
        brackets_balanced=brackets_ok,
        repetition_score=rep_score,
        max_repeated_lines=max_rep_lines,
    )


@dataclass
class FunctionalTestCase:
    name: str
    prompt: str
    test_code: str


DEFAULT_PYTHON_TEST_CASES: tuple[FunctionalTestCase, ...] = (
    FunctionalTestCase(
        name="add_numbers",
        prompt="def add(a: int, b: int) -> int:\n",
        test_code="assert add(2, 3) == 5\nassert add(-1, 1) == 0\n",
    ),
    FunctionalTestCase(
        name="fibonacci",
        prompt="def fibonacci(n: int) -> int:\n",
        test_code="assert fibonacci(0) == 0\nassert fibonacci(1) == 1\nassert fibonacci(6) == 8\n",
    ),
    FunctionalTestCase(
        name="is_even",
        prompt="def is_even(x: int) -> bool:\n",
        test_code="assert is_even(4) is True\nassert is_even(7) is False\n",
    ),
)


def run_functional_test_case(generated_code: str, test_code: str, timeout_sec: float = 2.0) -> tuple[bool, str]:
    """Execute generated code + unit assertions in an isolated subprocess with timeout."""
    syntax_ok, syntax_err = check_python_syntax(generated_code)
    if not syntax_ok:
        return False, f"SyntaxError before execution: {syntax_err}"

    script = f"{generated_code}\n\n{test_code}\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
    except subprocess.TimeoutExpired:
        return False, f"Timed out after {timeout_sec}s"

    if proc.returncode == 0:
        return True, "passed"
    err = (proc.stderr or proc.stdout).strip().splitlines()
    return False, err[-1] if err else f"exit code {proc.returncode}"
