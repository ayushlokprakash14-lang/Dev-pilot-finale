"""Bounded context management, read caching, and stale-observation prevention."""

from typing import Any

from pydantic import BaseModel, Field

from app.agent.llm import ConversationMessage, PlannedToolCall, ToolObservation
from app.models.errors import DevPilotError
from app.security.policy import SecurityPolicy
from app.storage.workspace_backend import LocalWorkspaceBackend, WorkspaceBackend


class CachedFileRead(BaseModel):
    """Snapshot of a file slice read from the workspace with revision metadata."""

    path: str
    start_line: int
    end_line: int
    mtime_ns: int = 0
    revision_token: str | None = None
    size_bytes: int
    total_lines: int
    content: str
    observed_step: int


class ContextManager(BaseModel):
    """Maintains bounded workspace context and avoids redundant unchanged file reads."""

    read_cache: dict[str, CachedFileRead] = Field(default_factory=dict)
    stale_paths: set[str] = Field(default_factory=set)
    last_listing_entries: list[str] = Field(default_factory=list)
    last_listing_valid: bool = False
    modified_files: list[str] = Field(default_factory=list)
    max_history_chars: int = Field(default=24_000, ge=2_000)
    max_history_messages: int = Field(default=16, ge=4)

    @staticmethod
    def _read_key(path: str, start_line: int, end_line: int | None) -> str:
        return f"{path}:{start_line}:{end_line if end_line is not None else 'EOF'}"

    def get_cached_read(
        self,
        *,
        path: str,
        start_line: int = 1,
        end_line: int | None = None,
        security_policy: SecurityPolicy,
        workspace_backend: WorkspaceBackend | None = None,
    ) -> dict[str, Any] | None:
        """Return cached read_file output only if the file in workspace storage is unchanged."""
        backend = workspace_backend or LocalWorkspaceBackend(security_policy)
        try:
            rel_path = security_policy.validate_virtual_path(path)
        except DevPilotError:
            return None

        if rel_path in self.stale_paths:
            return None

        key = self._read_key(rel_path, start_line, end_line)
        cached = self.read_cache.get(key)
        if cached is None:
            return None

        stat = backend.stat_path(rel_path)
        if not stat.exists or not stat.is_file:
            self.invalidate_path(rel_path)
            return None

        current_rev = stat.revision_token
        if cached.revision_token is not None and current_rev is not None:
            if current_rev != cached.revision_token or stat.size_bytes != cached.size_bytes:
                self.invalidate_path(rel_path)
                return None
        elif stat.size_bytes != cached.size_bytes:
            self.invalidate_path(rel_path)
            return None

        return {
            "path": cached.path,
            "start_line": cached.start_line,
            "end_line": cached.end_line,
            "total_lines": cached.total_lines,
            "content": cached.content,
            "cached": True,
            "note": f"Unchanged on disk since step {cached.observed_step}.",
        }

    def record_read(
        self,
        output: dict[str, Any],
        *,
        requested_end_line: int | None,
        step: int,
        security_policy: SecurityPolicy,
        workspace_backend: WorkspaceBackend | None = None,
    ) -> None:
        """Store a verified file read along with storage revision/size metadata."""
        rel_path = output.get("path")
        content = output.get("content")
        if not isinstance(rel_path, str) or not isinstance(content, str):
            return
        backend = workspace_backend or LocalWorkspaceBackend(security_policy)
        try:
            normalized_rel = security_policy.validate_virtual_path(rel_path)
            stat = backend.stat_path(normalized_rel)
        except (DevPilotError, OSError):
            return
        if not stat.exists or not stat.is_file:
            return

        start_line = int(output.get("start_line", 1))
        end_line = int(output.get("end_line", 0))
        total_lines = int(output.get("total_lines", 0))
        key = self._read_key(normalized_rel, start_line, requested_end_line)
        mtime_ns = 0
        if stat.revision_token and ":" in stat.revision_token:
            try:
                mtime_ns = int(stat.revision_token.split(":", 1)[0])
            except ValueError:
                mtime_ns = 0
        self.read_cache[key] = CachedFileRead(
            path=normalized_rel,
            start_line=start_line,
            end_line=end_line,
            mtime_ns=mtime_ns,
            revision_token=stat.revision_token,
            size_bytes=stat.size_bytes,
            total_lines=total_lines,
            content=content,
            observed_step=step,
        )
        self.stale_paths.discard(normalized_rel)

    def record_listing(self, output: dict[str, Any]) -> None:
        """Remember the latest workspace listing summary."""
        entries = output.get("entries") or []
        self.last_listing_entries = [
            f"{e.get('path')} ({e.get('type')})"
            for e in entries[:80]
            if isinstance(e, dict)
        ]
        self.last_listing_valid = True

    def invalidate_path(self, rel_path: str) -> None:
        """Invalidate cached observations for a mutated path and directory listing."""
        self.stale_paths.add(rel_path)
        self.last_listing_valid = False
        prefix = f"{rel_path}:"
        self.read_cache = {
            k: v for k, v in self.read_cache.items() if not k.startswith(prefix)
        }
        if rel_path not in self.modified_files:
            self.modified_files.append(rel_path)

    @staticmethod
    def find_parallel_mutation_conflicts(calls: list[PlannedToolCall]) -> set[int]:
        """Return indices of calls that conflict with an earlier mutation to the same path."""
        mutating = {"create_file", "edit_file", "delete_file"}
        seen_paths: set[str] = set()
        conflicts: set[int] = set()
        for idx, call in enumerate(calls):
            if call.name not in mutating:
                continue
            raw_path = str(call.arguments.get("path", "")).strip().replace("\\", "/")
            if not raw_path:
                continue
            if raw_path in seen_paths:
                conflicts.add(idx)
            else:
                seen_paths.add(raw_path)
        return conflicts

    def summarize_context(self) -> str:
        """Build a concise, bounded summary of current workspace observations."""
        parts: list[str] = []
        if self.last_listing_valid and self.last_listing_entries:
            parts.append("Known workspace entries: " + ", ".join(self.last_listing_entries[:30]))
        if self.read_cache:
            read_items = [
                f"{item.path} (lines {item.start_line}-{item.end_line}, {item.size_bytes}B)"
                for item in list(self.read_cache.values())[:15]
            ]
            parts.append("Cached unchanged reads: " + "; ".join(read_items))
        if self.modified_files:
            parts.append("Modified files so far: " + ", ".join(self.modified_files))
        if self.stale_paths:
            parts.append("Invalidated/modified paths: " + ", ".join(sorted(self.stale_paths)))
        summary = "\n".join(parts) if parts else "No workspace observations recorded yet."
        return summary[:2000]

    @staticmethod
    def _compact_observation(obs: ToolObservation, max_content_chars: int = 3000) -> ToolObservation:
        if not obs.output:
            return obs
        compacted_output = dict(obs.output)
        content = compacted_output.get("content")
        if isinstance(content, str) and len(content) > max_content_chars:
            compacted_output["content"] = (
                f"{content[:max_content_chars]}\n... [truncated for context budget]"
            )
        return obs.model_copy(update={"output": compacted_output})

    @staticmethod
    def _estimate_chars(msg: ConversationMessage) -> int:
        total = len(msg.text or "")
        for call in msg.tool_calls:
            total += len(call.name) + len(str(call.arguments))
        for obs in msg.tool_results:
            total += len(obs.tool_name) + len(str(obs.output or obs.error_message or ""))
        return total

    def build_bounded_history(
        self, history: list[ConversationMessage]
    ) -> list[ConversationMessage]:
        """Return a token-bounded copy of conversation history preserving initial plan + recent turns."""
        if not history:
            return []

        compacted: list[ConversationMessage] = []
        for msg in history:
            if msg.role == "tool" and msg.tool_results:
                compacted.append(
                    msg.model_copy(
                        update={
                            "tool_results": [
                                self._compact_observation(obs) for obs in msg.tool_results
                            ]
                        }
                    )
                )
            else:
                compacted.append(msg)

        total_chars = sum(self._estimate_chars(m) for m in compacted)
        if len(compacted) <= self.max_history_messages and total_chars <= self.max_history_chars:
            return compacted

        anchor = compacted[0]
        tail: list[ConversationMessage] = []
        budget = self.max_history_chars - self._estimate_chars(anchor) - 2200
        for msg in reversed(compacted[1:]):
            msg_size = self._estimate_chars(msg)
            if len(tail) >= self.max_history_messages - 2:
                break
            if tail and msg_size > budget:
                break
            tail.append(msg)
            budget -= msg_size

        tail.reverse()
        # Never orphan a function_response ('tool') turn without its signed 'model' function_call turn.
        while tail and tail[0].role == "tool":
            tail.pop(0)
        summary_msg = ConversationMessage(
            role="user",
            text=f"[Context Summary — Earlier turns trimmed for budget]\n{self.summarize_context()}",
        )
        return [anchor, summary_msg, *tail]
