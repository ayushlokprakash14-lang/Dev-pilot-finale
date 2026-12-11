"""Automated verification and evidence-backed objective & workspace checks."""

from abc import ABC, abstractmethod
from enum import StrEnum
import hashlib
from pathlib import PurePosixPath
import re
from typing import Any

from pydantic import BaseModel, Field

from app.models.errors import DevPilotError
from app.security.policy import SecurityPolicy
from app.storage.workspace_backend import LocalWorkspaceBackend, WorkspaceBackend


class VerificationStatus(StrEnum):
    """Outcome of a verification check."""

    PASSED = "passed"
    PARTIAL = "partial"
    FAILED = "failed"
    SKIPPED = "skipped"


class VerificationResult(BaseModel):
    """Evidence-backed verification summary produced from real tool output or disk state."""

    check_name: str
    status: VerificationStatus
    exit_code: int | None = None
    summary: str
    evidence: list[str] = Field(default_factory=list)


class FileExpectation(BaseModel):
    """Expected workspace disk state produced by executed file tools."""

    path: str
    action: str  # "create_file" | "edit_file" | "delete_file"
    expected_substring: str | None = None
    expected_min_bytes: int | None = None
    expected_sha256: str | None = None


def _normalize_rel_token(raw_path: str) -> str:
    """Normalize separators and strip only leading './' while preserving '..' and '/'."""
    normalized = raw_path.strip().replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized


class BaseVerifier(ABC):
    """Interface for test runners and verification checks (pytest, playwright, etc.)."""

    @abstractmethod
    def verify(self) -> VerificationResult:
        """Run verification and return observed evidence."""


class WorkspaceFileVerifier(BaseVerifier):
    """Verify actual workspace state against executed file operations."""

    def __init__(
        self,
        *,
        security_policy: SecurityPolicy,
        expectations: list[FileExpectation] | None = None,
        workspace_backend: WorkspaceBackend | None = None,
    ) -> None:
        self.security_policy = security_policy
        self.expectations = expectations or []
        self.workspace_backend = workspace_backend or LocalWorkspaceBackend(security_policy)

    def verify(self) -> VerificationResult:
        """Inspect actual files inside WorkspaceBackend/Guard and verify expectations."""
        if not self.workspace_backend.is_root_valid():
            label = self.security_policy.workspace_guard.workspace_label
            display_name = PurePosixPath(label.replace("\\", "/")).name or "workspace"
            return VerificationResult(
                check_name="workspace_file_verification",
                status=VerificationStatus.FAILED,
                summary="Configured workspace root does not exist or is not a directory.",
                evidence=[f"Missing workspace root: {display_name}"],
            )

        if not self.expectations:
            display_name = (
                PurePosixPath(self.workspace_backend.workspace_label.replace("\\", "/")).name
                or "workspace"
            )
            return VerificationResult(
                check_name="workspace_file_verification",
                status=VerificationStatus.PASSED,
                summary="Verified workspace root is accessible; no file mutations were requested.",
                evidence=[f"Workspace root verified: {display_name}"],
            )

        # Collapse multiple edits to the same path while tracking all assertions in order.
        latest_action_by_path: dict[str, FileExpectation] = {}
        edit_substrings_by_path: dict[str, list[str]] = {}
        for exp in self.expectations:
            norm_path = _normalize_rel_token(exp.path)
            latest_action_by_path[norm_path] = exp.model_copy(update={"path": norm_path})
            if exp.action == "delete_file":
                edit_substrings_by_path.pop(norm_path, None)
            elif exp.action == "create_file":
                edit_substrings_by_path[norm_path] = []
            elif exp.action == "edit_file" and exp.expected_substring:
                edit_substrings_by_path.setdefault(norm_path, []).append(
                    exp.expected_substring
                )

        evidence: list[str] = []
        failures: list[str] = []

        for rel_path, latest in latest_action_by_path.items():
            try:
                canonical_rel = self.security_policy.validate_virtual_path(rel_path)
            except DevPilotError as exc:
                failures.append(f"{rel_path}: security validation failed ({exc.message})")
                continue

            stat = self.workspace_backend.stat_path(canonical_rel)
            if latest.action == "delete_file":
                if stat.exists:
                    failures.append(f"{rel_path}: expected file to be deleted, but it still exists.")
                else:
                    evidence.append(f"{rel_path}: confirmed deleted from workspace.")
                continue

            if not stat.exists or not stat.is_file:
                failures.append(f"{rel_path}: expected file is missing on disk.")
                continue

            try:
                content, size_bytes, actual_sha256 = self.workspace_backend.read_verified_file(
                    canonical_rel
                )
            except (OSError, UnicodeDecodeError, FileNotFoundError) as exc:
                failures.append(f"{rel_path}: unable to read UTF-8 file ({exc}).")
                continue

            if latest.expected_min_bytes is not None and size_bytes < latest.expected_min_bytes:
                failures.append(
                    f"{rel_path}: expected at least {latest.expected_min_bytes} bytes, found {size_bytes}."
                )
                continue

            if latest.expected_sha256 is not None:
                if actual_sha256 != latest.expected_sha256:
                    failures.append(
                        f"{rel_path}: file content on disk does not match created content."
                    )
                    continue

            required_substrings = edit_substrings_by_path.get(rel_path, [])
            missing_substrings = [s for s in required_substrings if s not in content]
            if missing_substrings:
                failures.append(
                    f"{rel_path}: edited snippet not found on disk after execution."
                )
                continue

            evidence.append(f"{rel_path}: verified on disk ({size_bytes} bytes).")

        if failures:
            return VerificationResult(
                check_name="workspace_file_verification",
                status=VerificationStatus.FAILED,
                summary=f"Workspace verification failed for {len(failures)} file check(s).",
                evidence=failures + evidence,
            )

        return VerificationResult(
            check_name="workspace_file_verification",
            status=VerificationStatus.PASSED,
            summary=f"Verified {len(latest_action_by_path)} modified workspace path(s) on disk.",
            evidence=evidence,
        )


_DIR_SEG = r"\.?[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*"
_DIR_TOKEN_PATTERN = rf"((?:\.\./)*(?:\.\.|{_DIR_SEG})(?:/(?:\.\.|{_DIR_SEG}))*)"
_FILENAME_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])"
    r"((?:[A-Za-z]:/|/)?(?:\.\./)*[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*\.(?:py|md|txt|json|js|ts|tsx|jsx|css|html|yaml|yml|ini|toml))"
    r"(?![A-Za-z0-9_/-]|\.[A-Za-z0-9_.-])"
)
_DIR_NAMED_RE = re.compile(
    r"\b(?:directory|folder|dir|subdirectory|subdir)\s+(?:named|called)\s+"
    rf"([`\"']?){_DIR_TOKEN_PATTERN}/?\1",
    re.IGNORECASE,
)
_DIR_KEYWORD_DIRECT_RE = re.compile(
    r"\b(?:inside|under|within|into|in)\s+(?:(?:the|a|an)\s+)?"
    r"(?:directory|folder|dir|subdirectory|subdir)\s+(?!(?:named|called)\b)"
    rf"([`\"']?){_DIR_TOKEN_PATTERN}/?\1",
    re.IGNORECASE,
)
_DIR_BEFORE_KEYWORD_RE = re.compile(
    rf"([`\"']?){_DIR_TOKEN_PATTERN}/?\1"
    r"\s+(?:folder|directory|dir|subdirectory|subdir)\b(?!\s+(?:named|called)\b)",
    re.IGNORECASE,
)
_DIR_PREP_RE = re.compile(
    r"\b(?:inside|under|within|into)\s+(?:the\s+)?"
    rf"([`\"']?){_DIR_TOKEN_PATTERN}/?\1",
    re.IGNORECASE,
)
_DIR_IN_PREP_RE = re.compile(
    rf"\bin\s+(?:the\s+)?([`\"']?){_DIR_TOKEN_PATTERN}/?\1",
    re.IGNORECASE,
)
_DIR_PRONOUN_REF_RE = re.compile(
    r"\b(?:inside|within|under|into|in)\s+(?:(?:it|this|that)\b|"
    r"(?:this|that|the\s+same)\s+(?:directory|folder|dir|subdirectory|subdir)\b)",
    re.IGNORECASE,
)
_TRAILING_SLASH_DIR_RE = re.compile(
    rf"(?<![A-Za-z0-9_./-])(){_DIR_TOKEN_PATTERN}/(?=[\s,;:.]|$)"
)
_STOPWORD_NON_DIRS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "this",
        "that",
        "these",
        "those",
        "any",
        "some",
        "every",
        "each",
        "another",
        "other",
        "my",
        "our",
        "your",
        "it",
        "its",
        "they",
        "them",
        "their",
        "there",
        "here",
        "in",
        "inside",
        "under",
        "within",
        "into",
        "from",
        "to",
        "of",
        "for",
        "at",
        "on",
        "by",
        "with",
        "outside",
        "about",
        "and",
        "or",
        "not",
        "no",
        "named",
        "called",
        "directory",
        "folder",
        "dir",
        "subdirectory",
        "subdir",
        "path",
        "workspace",
        "project",
        "root",
        "memory",
        "disk",
        "place",
        "detail",
        "summary",
        "order",
        "state",
        "mode",
        "effect",
        "create",
        "write",
        "add",
        "generate",
        "edit",
        "update",
        "modify",
        "fix",
        "change",
        "implement",
        "replace",
        "delete",
        "remove",
        "read",
        "inspect",
        "confirm",
        "verify",
        "check",
        "all",
        "both",
        "three",
        "two",
        "one",
    }
)
_ADJECTIVE_DIR_WORDS: frozenset[str] = frozenset(
    {
        "new",
        "existing",
        "temporary",
        "temp",
        "empty",
        "fresh",
        "current",
        "main",
        "same",
        "different",
        "separate",
        "dedicated",
        "nested",
        "specified",
        "given",
        "following",
        "target",
        "selected",
        "configured",
        "local",
        "single",
        "specific",
        "plain",
        "simple",
        "default",
        "entire",
        "whole",
        "working",
        "active",
        "original",
        "initial",
        "final",
        "first",
        "second",
        "next",
        "previous",
        "last",
        "clean",
        "appropriate",
        "relevant",
        "parent",
        "child",
        "sub",
    }
)
_NON_DIR_WORDS: frozenset[str] = _STOPWORD_NON_DIRS | _ADJECTIVE_DIR_WORDS
_NEGATED_CLAUSE_RE = re.compile(
    r"\b(?:do\s+not|don't|never|must\s+not|without|no\s+files\s+will\s+be)\b[^.!?\n]*",
    re.IGNORECASE,
)
_CREATE_EDIT_VERBS = re.compile(
    r"\b(create|write|add|generate|edit|update|modify|fix|change|implement|replace)\b",
    re.IGNORECASE,
)
_EDIT_ONLY_VERBS = re.compile(r"\b(edit|update|modify|fix|change|replace)\b", re.IGNORECASE)
_CREATE_VERBS = re.compile(r"\b(create|write|add|generate|implement)\b", re.IGNORECASE)
_DELETE_VERBS = re.compile(r"\b(delete|remove|unlink|erase)\b", re.IGNORECASE)
_READ_VERIFY_VERBS = re.compile(
    r"\b(read|inspect|confirm|verify|check|exist|exists)\b", re.IGNORECASE
)

# Content-level verification helpers. These only extract unambiguous, quoted identifiers
# and never guess at symbol names from free-form prose.
_QUOTED_FRAGMENT_RE = re.compile(r"`([^`\n]{1,160})`|\"([^\"\n]{1,160})\"|'([^'\n]{1,160})'")
_SYMBOL_DECL_RE = re.compile(r"\b(def|class|function|func)\s+([A-Za-z_][A-Za-z0-9_]*)")
# Plain English often sits between the declaration keyword and the real name
# ("a function called X", "a class named Y"). A connector word is never a symbol name.
_CONNECTOR_WORDS: frozenset[str] = frozenset(
    {
        "called",
        "defined",
        "named",
        "return",
        "returns",
        "returning",
        "taking",
        "that",
        "takes",
        "which",
        "with",
    }
)
# Connectors that introduce a name, so the next identifier is the symbol name even
# when it is not quoted. Other connectors only count when the name is quoted.
_NAMING_CONNECTORS: frozenset[str] = frozenset({"called", "named", "defined"})
_SYMBOL_CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\(\)")
_SYMBOL_CONTEXT_RE = re.compile(
    r"\b(function|functions|class|classes|method|methods|implement|implements|"
    r"implemented|define|defines|defined|export|exports|helper|helpers|api)\b",
    re.IGNORECASE,
)
_TEST_REQUEST_RE = re.compile(r"\b(tests?|pytest|unit\s+tests?|test\s+files?)\b", re.IGNORECASE)
_IDENTIFIER_ONLY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_TRIVIAL_SYMBOL_WORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "if",
        "in",
        "into",
        "is",
        "it",
        "must",
        "new",
        "not",
        "of",
        "on",
        "or",
        "should",
        "that",
        "the",
        "then",
        "this",
        "to",
        "will",
        "with",
        "pytest",
        "python",
        "json",
        "yaml",
        "true",
        "false",
        "none",
        "null",
        "self",
        "test",
        "tests",
    }
)
_TEXT_FILE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".py",
        ".md",
        ".txt",
        ".json",
        ".js",
        ".ts",
        ".tsx",
        ".jsx",
        ".css",
        ".html",
        ".yaml",
        ".yml",
        ".ini",
        ".toml",
        ".cfg",
        ".rst",
    }
)


def _is_test_file(rel_path: str) -> bool:
    """Return True when a path is a conventional test file path."""
    parts = PurePosixPath(rel_path).parts
    name = parts[-1].lower() if parts else ""
    if any(part.lower() in {"tests", "test"} for part in parts[:-1]):
        return True
    return name.startswith("test_") or name.endswith("_test.py")


def _is_trivial_symbol(name: str) -> bool:
    return (
        len(name) < 2
        or name.lower() in _TRIVIAL_SYMBOL_WORDS
        or name.lower() in _CONNECTOR_WORDS
        or not _IDENTIFIER_ONLY_RE.fullmatch(name)
        or name in {"def", "class", "function", "func", "return", "import", "from"}
    )


class ObjectiveVerifier(BaseVerifier):
    """Independently compares the user objective against actual disk state and execution results."""

    def __init__(
        self,
        *,
        objective: str,
        security_policy: SecurityPolicy,
        expectations: list[FileExpectation] | None = None,
        modified_files: list[str] | None = None,
        expected_outcomes: list[str] | None = None,
        plan_summary: str = "",
        plan_steps: list[str] | None = None,
        observed_paths: list[str] | None = None,
        observed_directories: list[str] | None = None,
        workspace_backend: WorkspaceBackend | None = None,
    ) -> None:
        self.objective = objective
        self.security_policy = security_policy
        self.workspace_backend = workspace_backend or LocalWorkspaceBackend(security_policy)
        self.expectations = expectations or []
        self.plan_summary = plan_summary or ""
        self.plan_steps = [s for s in (plan_steps or []) if isinstance(s, str)]
        self.modified_files = {_normalize_rel_token(p) for p in (modified_files or [])}
        self.expected_outcomes = expected_outcomes or []
        self.observed_paths = [
            _normalize_rel_token(p) for p in (observed_paths or []) if p and p.strip()
        ]
        self.observed_directories = [
            _normalize_rel_token(d).rstrip("/")
            for d in (observed_directories or [])
            if d and d.strip() and _normalize_rel_token(d) != "."
        ]

    @staticmethod
    def _positive_text(text: str) -> str:
        """Remove negated constraint clauses so 'do not create/modify/delete' is not misread."""
        return _NEGATED_CLAUSE_RE.sub("", text)

    def _extract_directory_hint_spans(
        self,
        norm_text: str,
        *,
        known_qualified: list[str] | None = None,
    ) -> list[tuple[int, str]]:
        """Extract ordered (offset, directory) hints without mistaking adjectives for folders."""
        qualified_prefixes = {
            PurePosixPath(p).parent.as_posix() for p in (known_qualified or []) if "/" in p
        }
        for obs_dir in self.observed_directories:
            qualified_prefixes.add(obs_dir)

        spans: list[tuple[int, int, str]] = []

        def _overlaps_existing(start: int, end: int) -> bool:
            return any(not (end <= s or start >= e) for s, e, _ in spans)

        def _try_add(
            start: int,
            end: int,
            raw_cand: str,
            *,
            quote_char: str,
            explicit_name: bool,
            require_existing_or_qualified: bool,
        ) -> None:
            if _overlaps_existing(start, end):
                return
            candidate = _normalize_rel_token(raw_cand).rstrip("/")
            if not candidate or _FILENAME_RE.fullmatch(candidate):
                return

            lower = candidate.lower()
            is_quoted = bool(quote_char)
            has_slash = "/" in candidate
            is_existing_dir = False
            if not candidate.startswith("..") and not candidate.startswith("/"):
                is_existing_dir = self.workspace_backend.dir_exists(candidate)
            is_known = is_existing_dir or candidate in qualified_prefixes

            if explicit_name:
                if not is_quoted and not has_slash and lower in _STOPWORD_NON_DIRS:
                    return
            else:
                if not is_quoted and not has_slash:
                    if lower in _STOPWORD_NON_DIRS:
                        return
                    if lower in _ADJECTIVE_DIR_WORDS and not is_known:
                        return

            if require_existing_or_qualified and not is_quoted and not has_slash and not is_known:
                return

            spans.append((start, end, candidate))

        for match in _DIR_NAMED_RE.finditer(norm_text):
            _try_add(
                match.start(),
                match.end(),
                match.group(2),
                quote_char=match.group(1),
                explicit_name=True,
                require_existing_or_qualified=False,
            )

        for match in _DIR_KEYWORD_DIRECT_RE.finditer(norm_text):
            _try_add(
                match.start(),
                match.end(),
                match.group(2),
                quote_char=match.group(1),
                explicit_name=False,
                require_existing_or_qualified=False,
            )

        for match in _DIR_BEFORE_KEYWORD_RE.finditer(norm_text):
            _try_add(
                match.start(),
                match.end(),
                match.group(2),
                quote_char=match.group(1),
                explicit_name=False,
                require_existing_or_qualified=False,
            )

        for match in _TRAILING_SLASH_DIR_RE.finditer(norm_text):
            _try_add(
                match.start(),
                match.end(),
                match.group(2),
                quote_char="",
                explicit_name=False,
                require_existing_or_qualified=False,
            )

        for match in _DIR_PREP_RE.finditer(norm_text):
            _try_add(
                match.start(),
                match.end(),
                match.group(2),
                quote_char=match.group(1),
                explicit_name=False,
                require_existing_or_qualified=False,
            )

        for match in _DIR_IN_PREP_RE.finditer(norm_text):
            _try_add(
                match.start(),
                match.end(),
                match.group(2),
                quote_char=match.group(1),
                explicit_name=False,
                require_existing_or_qualified=True,
            )

        # Collect earlier directory-qualified path parents so pronouns after e.g. 'reports/a.txt'
        # can also resolve to the nearest prior directory if no explicit folder hint preceded them.
        qualified_parent_spans: list[tuple[int, str]] = []
        for fmatch in _FILENAME_RE.finditer(norm_text):
            tok = _normalize_rel_token(fmatch.group(1))
            if self._is_qualified_path(tok):
                parent = PurePosixPath(tok).parent.as_posix()
                if parent and parent != ".":
                    qualified_parent_spans.append((fmatch.start(), parent))

        # Resolve anaphoric directory references ("inside it", "within it", "in that folder")
        # strictly to the nearest valid previously established directory.
        for ref_match in _DIR_PRONOUN_REF_RE.finditer(norm_text):
            if _overlaps_existing(ref_match.start(), ref_match.end()):
                continue
            prior_candidates: list[tuple[int, str]] = [
                (s, cand) for s, _, cand in spans if s < ref_match.start()
            ]
            prior_candidates.extend(
                (pos, parent) for pos, parent in qualified_parent_spans if pos < ref_match.start()
            )
            if not prior_candidates:
                continue
            prior_candidates.sort(key=lambda item: item[0])
            nearest_dir = prior_candidates[-1][1]
            spans.append((ref_match.start(), ref_match.end(), nearest_dir))

        spans.sort(key=lambda item: item[0])
        return [(start, cand) for start, _, cand in spans]

    def _extract_directory_hints(self, known_qualified: list[str] | None = None) -> list[str]:
        """Extract explicit directory targets mentioned in the objective."""
        norm_obj = self._positive_text(self.objective).replace("\\", "/")
        hints: list[str] = []
        for _, cand in self._extract_directory_hint_spans(norm_obj, known_qualified=known_qualified):
            if cand not in hints:
                hints.append(cand)
        return hints

    @staticmethod
    def _is_qualified_path(path: str) -> bool:
        return "/" in path and not path.startswith("..") and not path.startswith("/")

    def _extract_target_paths(self) -> list[str]:
        """Extract and normalize target deliverable paths without false root-basename duplicates."""
        positive_objective = self._positive_text(self.objective)
        norm_positive_objective = positive_objective.replace("\\", "/")
        sources = (positive_objective, *self.expected_outcomes)

        raw_matches: list[tuple[str, int, int, str]] = []
        for source_idx, source in enumerate(sources):
            norm_source = source.replace("\\", "/")
            for match in _FILENAME_RE.finditer(norm_source):
                token = _normalize_rel_token(match.group(1))
                if token:
                    raw_matches.append((token, source_idx, match.start(), norm_source[: match.start()]))

        # Collect all known directory-qualified paths from mutations, observations, and text.
        known_qualified: list[str] = []
        for candidate in (
            *[exp.path for exp in self.expectations],
            *self.modified_files,
            *self.observed_paths,
            *(tok for tok, _, _, _ in raw_matches),
        ):
            norm = _normalize_rel_token(candidate)
            if self._is_qualified_path(norm) and norm not in known_qualified:
                known_qualified.append(norm)

        hint_spans = self._extract_directory_hint_spans(
            norm_positive_objective, known_qualified=known_qualified
        )
        dir_hints: list[str] = []
        for _, cand in hint_spans:
            if cand not in dir_hints:
                dir_hints.append(cand)
        primary_dir_hint = dir_hints[0] if len(dir_hints) == 1 else None

        qualified_by_basename: dict[str, list[str]] = {}
        for qpath in known_qualified:
            bname = PurePosixPath(qpath).name.lower()
            qualified_by_basename.setdefault(bname, [])
            if qpath not in qualified_by_basename[bname]:
                qualified_by_basename[bname].append(qpath)

        resolved_targets: list[str] = []
        seen_lower: set[str] = set()
        preceding_clause_dir: str | None = None
        has_positive_mutation_verb = bool(_CREATE_EDIT_VERBS.search(positive_objective))

        def _add_target(path: str) -> None:
            key = path.lower()
            if key not in seen_lower:
                seen_lower.add(key)
                resolved_targets.append(path)

        for token, source_idx, match_start, prefix_text in raw_matches:
            # Preserve unsafe/traversal/absolute tokens directly for security validation.
            if token.startswith("/") or token.startswith("..") or (len(token) >= 2 and token[1] == ":"):
                _add_target(token)
                continue

            if "/" in token:
                _add_target(token)
                if source_idx == 0:
                    parent = PurePosixPath(token).parent.as_posix()
                    if parent and parent != ".":
                        preceding_clause_dir = parent
                continue

            # Bare basename (no directory prefix):
            preceding_dir_hints = [cand for pos, cand in hint_spans if pos < match_start]
            in_read_preamble = (
                source_idx == 0
                and has_positive_mutation_verb
                and not _CREATE_EDIT_VERBS.search(prefix_text)
                and not preceding_dir_hints
            )
            matched_qualified = qualified_by_basename.get(token.lower(), [])

            local_dir_hint: str | None = primary_dir_hint
            if source_idx == 0 and local_dir_hint is None and preceding_dir_hints:
                local_dir_hint = preceding_dir_hints[-1]

            if local_dir_hint and not in_read_preamble:
                _add_target(f"{local_dir_hint}/{token}")
                continue

            if matched_qualified and not in_read_preamble:
                for qpath in matched_qualified:
                    _add_target(qpath)
                continue

            if source_idx == 0 and preceding_clause_dir and not in_read_preamble:
                _add_target(f"{preceding_clause_dir}/{token}")
                continue

            _add_target(token)

        return resolved_targets

    @staticmethod
    def _sentence_around(text: str, start: int) -> str:
        """Return the sentence that contains the given offset."""
        begin = 0
        for idx in range(start - 1, -1, -1):
            if text[idx] in ".!?\n;":
                begin = idx + 1
                break
        end = len(text)
        for idx in range(start, len(text)):
            if text[idx] in ".!?\n;":
                end = idx
                break
        return text[begin:end]

    def _plan_texts(self) -> list[str]:
        return [self.plan_summary, *self.plan_steps, *self.expected_outcomes]

    def _symbol_after_connector(self, text: str, start: int, connector: str) -> str | None:
        """Return the real symbol name that follows a connector word, if it is clear.

        Naming connectors ("called", "named", "defined") take the next identifier in the
        same sentence. Other connectors ("that", "with", "returning") only count when the
        next identifier is quoted, so prose is still never guessed into a symbol name.
        """
        tail = text[start : start + 80]
        for idx, char in enumerate(tail):
            if char in ".!?;\n":
                tail = tail[:idx]
                break
        if connector in _NAMING_CONNECTORS:
            match = re.search(r"[`\"']?([A-Za-z_][A-Za-z0-9_]*)", tail)
            return match.group(1) if match else None
        match = re.match(r"\s*[`\"']([A-Za-z_][A-Za-z0-9_]*)[`\"']", tail)
        return match.group(1) if match else None

    def _extract_promised_symbols(self) -> list[tuple[str, str]]:
        """Extract unambiguous function/class names promised by the objective or plan."""
        promised: dict[str, str] = {}

        def _add(name: str, kind: str) -> None:
            if _is_trivial_symbol(name):
                return
            if name not in promised:
                promised[name] = kind

        for text in [self.objective, *self._plan_texts()]:
            for match in _SYMBOL_DECL_RE.finditer(text):
                keyword = match.group(1).lower()
                kind = "class" if keyword == "class" else "function"
                name = match.group(2)
                if name.lower() in _CONNECTOR_WORDS:
                    name = self._symbol_after_connector(text, match.end(), name.lower())
                    if name is None:
                        continue
                _add(name, kind)
            for match in _SYMBOL_CALL_RE.finditer(text):
                _add(match.group(1), "function")
            for match in _QUOTED_FRAGMENT_RE.finditer(text):
                raw = next((g for g in match.groups() if g is not None), "").strip()
                if not _IDENTIFIER_ONLY_RE.fullmatch(raw):
                    continue
                sentence = self._sentence_around(text, match.start())
                if _SYMBOL_CONTEXT_RE.search(sentence):
                    _add(raw, "function")

        return list(promised.items())

    def _extract_promised_paths(self) -> list[str]:
        """Extract quoted/backticked file paths the plan said it would create."""
        promised: list[str] = []
        for text in self._plan_texts():
            for match in _QUOTED_FRAGMENT_RE.finditer(text):
                raw = next((g for g in match.groups() if g is not None), "").strip()
                if not raw or not _FILENAME_RE.fullmatch(raw):
                    continue
                suffix = PurePosixPath(_normalize_rel_token(raw)).suffix.lower()
                if suffix not in _TEXT_FILE_EXTENSIONS:
                    continue
                norm = _normalize_rel_token(raw)
                if norm not in promised:
                    promised.append(norm)
        return promised

    def _collect_run_file_contents(self) -> tuple[dict[str, str], list[str]]:
        """Read back every text file the run created or edited from the workspace backend."""
        latest_action_by_path: dict[str, str] = {}
        touched: list[str] = []
        for exp in self.expectations:
            norm = _normalize_rel_token(exp.path)
            latest_action_by_path[norm] = exp.action
            if norm not in touched:
                touched.append(norm)
        for path in self.modified_files:
            norm = _normalize_rel_token(path)
            if norm not in touched:
                touched.append(norm)

        contents: dict[str, str] = {}
        failures: list[str] = []
        for rel_path in sorted(touched, key=str.lower):
            if latest_action_by_path.get(rel_path) == "delete_file":
                continue
            try:
                canonical_rel = self.security_policy.validate_virtual_path(rel_path)
            except DevPilotError:
                # Security validation is already reported by the deliverable checks.
                continue
            if PurePosixPath(canonical_rel).suffix.lower() not in _TEXT_FILE_EXTENSIONS:
                continue
            stat = self.workspace_backend.stat_path(canonical_rel)
            if not stat.exists or not stat.is_file:
                continue
            try:
                content, _size_bytes, _sha256 = self.workspace_backend.read_verified_file(
                    canonical_rel
                )
            except (OSError, UnicodeDecodeError, FileNotFoundError):
                continue
            if not content.strip():
                failures.append(
                    f"declared file {canonical_rel} is empty or whitespace-only."
                )
                continue
            contents[canonical_rel] = content
        return contents, failures

    def _verify_content_requirements(self) -> list[str]:
        """Check file contents for non-empty content, promised symbols, and test references."""
        contents, failures = self._collect_run_file_contents()
        promised_symbols = self._extract_promised_symbols()

        for rel_path in self._extract_promised_paths():
            try:
                canonical_rel = self.security_policy.validate_virtual_path(rel_path)
            except DevPilotError:
                continue
            stat = self.workspace_backend.stat_path(canonical_rel)
            if not stat.exists or not stat.is_file:
                failures.append(f"declared file {canonical_rel} was not created.")

        for name, kind in promised_symbols:
            pattern = re.compile(rf"\b{re.escape(name)}\b")
            if not any(pattern.search(content) for content in contents.values()):
                failures.append(
                    f"declared {kind} {name} not found in any modified file."
                )

        positive_objective = self._positive_text(self.objective)
        supported_function_names = [
            name for name, kind in promised_symbols if kind == "function"
        ]
        if _TEST_REQUEST_RE.search(positive_objective) and supported_function_names:
            test_paths = sorted(
                (
                    rel_path
                    for rel_path in contents
                    if _is_test_file(rel_path)
                ),
                key=str.lower,
            )
            if not test_paths:
                failures.append(
                    "objective requests tests, but no test file was created or edited."
                )
            else:
                for name in supported_function_names:
                    pattern = re.compile(rf"\b{re.escape(name)}\b")
                    if not any(pattern.search(contents[path]) for path in test_paths):
                        subject = (
                            f"test file {test_paths[0]}"
                            if len(test_paths) == 1
                            else f"test files {', '.join(test_paths)}"
                        )
                        failures.append(
                            f"{subject} does not reference declared function {name}."
                        )

        return failures

    def verify(self) -> VerificationResult:
        """Verify both disk/storage mutations and whether objective deliverables were achieved."""
        disk_result = WorkspaceFileVerifier(
            security_policy=self.security_policy,
            expectations=self.expectations,
            workspace_backend=self.workspace_backend,
        ).verify()

        if disk_result.status == VerificationStatus.FAILED:
            has_verified_items = any(
                "verified on disk" in item or "confirmed deleted" in item
                for item in disk_result.evidence
            )
            return VerificationResult(
                check_name="objective_and_workspace_verification",
                status=VerificationStatus.PARTIAL if has_verified_items else VerificationStatus.FAILED,
                summary=disk_result.summary,
                evidence=disk_result.evidence,
            )

        positive_objective = self._positive_text(self.objective)
        target_paths = self._extract_target_paths()
        wants_create_or_edit = bool(_CREATE_EDIT_VERBS.search(positive_objective))
        wants_edit_only = bool(_EDIT_ONLY_VERBS.search(positive_objective)) and not bool(
            _CREATE_VERBS.search(positive_objective)
        )
        wants_delete_only = bool(_DELETE_VERBS.search(positive_objective)) and not wants_create_or_edit
        wants_read_verify = bool(_READ_VERIFY_VERBS.search(positive_objective))

        evidence = list(disk_result.evidence)
        missing_or_incomplete: list[str] = []
        verified_read_targets: list[str] = []

        for rel_path in target_paths:
            try:
                canonical_rel = self.security_policy.validate_virtual_path(rel_path)
            except DevPilotError as exc:
                missing_or_incomplete.append(
                    f"{rel_path}: security boundary check failed ({exc.message})"
                )
                continue

            deleted_by_agent = any(
                _normalize_rel_token(exp.path) == canonical_rel and exp.action == "delete_file"
                for exp in self.expectations
            )
            stat = self.workspace_backend.stat_path(canonical_rel)

            if wants_delete_only:
                if stat.exists:
                    missing_or_incomplete.append(
                        f"{canonical_rel}: objective requested deletion, but file still exists on disk."
                    )
                elif not deleted_by_agent and not self.expectations:
                    missing_or_incomplete.append(
                        f"{canonical_rel}: file is absent, but no verified delete action occurred."
                    )
                continue

            if wants_create_or_edit and not deleted_by_agent:
                if not stat.exists:
                    missing_or_incomplete.append(
                        f"{canonical_rel}: requested deliverable does not exist on disk."
                    )
                    continue
                if wants_edit_only and canonical_rel not in self.modified_files:
                    if canonical_rel.lower() in positive_objective.lower() and not self.expectations:
                        missing_or_incomplete.append(
                            f"{canonical_rel}: objective requested modification, but no edit was executed."
                        )
                continue

            if wants_read_verify and not deleted_by_agent:
                if not stat.exists or not stat.is_file:
                    missing_or_incomplete.append(
                        f"{canonical_rel}: expected file does not exist on disk."
                    )
                else:
                    verified_line = f"{canonical_rel}: verified on disk ({stat.size_bytes} bytes)."
                    if verified_line not in evidence:
                        verified_read_targets.append(verified_line)

        evidence.extend(verified_read_targets)

        if missing_or_incomplete:
            has_successes = bool(verified_read_targets) or (
                bool(self.expectations)
                and any(
                    "verified on disk" in item or "confirmed deleted" in item
                    for item in disk_result.evidence
                )
            )
            status = (
                VerificationStatus.PARTIAL if has_successes else VerificationStatus.FAILED
            )
            summary = (
                f"Objective partially completed ({len(missing_or_incomplete)} unmet deliverable check(s))."
                if status == VerificationStatus.PARTIAL
                else f"Objective verification failed ({len(missing_or_incomplete)} unmet deliverable check(s))."
            )
            return VerificationResult(
                check_name="objective_and_workspace_verification",
                status=status,
                summary=summary,
                evidence=missing_or_incomplete + evidence,
            )

        content_failures = self._verify_content_requirements()
        if content_failures:
            return VerificationResult(
                check_name="objective_and_workspace_verification",
                status=VerificationStatus.FAILED,
                summary=(
                    "Objective verification failed "
                    f"({len(content_failures)} unmet content check(s))."
                ),
                evidence=content_failures + evidence,
            )

        summary = disk_result.summary
        if verified_read_targets and not self.expectations:
            summary = f"Verified {len(verified_read_targets)} inspected workspace path(s) on disk."

        return VerificationResult(
            check_name="objective_and_workspace_verification",
            status=VerificationStatus.PASSED,
            summary=summary,
            evidence=evidence,
        )


def summarize_verification(results: list[VerificationResult]) -> dict[str, Any]:
    """Produce a concise status summary across verification results."""
    if not results:
        return {"overall": VerificationStatus.SKIPPED.value, "passed": 0, "failed": 0}
    passed = sum(1 for r in results if r.status == VerificationStatus.PASSED)
    failed = sum(
        1
        for r in results
        if r.status in (VerificationStatus.FAILED, VerificationStatus.PARTIAL)
    )
    overall = (
        VerificationStatus.FAILED.value if failed > 0 else VerificationStatus.PASSED.value
    )
    return {"overall": overall, "passed": passed, "failed": failed}
