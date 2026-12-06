"""Pure-Python Aho-Corasick multi-pattern automaton for O(N + M + Z) scanning."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


@dataclass
class _Node:
    children: dict[str, int] = field(default_factory=dict)
    fail: int = 0
    outputs: list[tuple[str, str]] = field(default_factory=list)  # (pattern, label)


class AhoCorasickMatcher:
    """Deterministic multi-pattern string matcher with word-boundary awareness."""

    def __init__(self, patterns: list[tuple[str, str]]) -> None:
        self._nodes: list[_Node] = [_Node()]
        for raw_pat, label in patterns:
            pat = raw_pat.lower().strip()
            if not pat:
                continue
            state = 0
            for ch in pat:
                nxt = self._nodes[state].children.get(ch)
                if nxt is None:
                    nxt = len(self._nodes)
                    self._nodes[state].children[ch] = nxt
                    self._nodes.append(_Node())
                state = nxt
            self._nodes[state].outputs.append((pat, label))
        self._build_failure_links()

    def _build_failure_links(self) -> None:
        queue: deque[int] = deque()
        for nxt in self._nodes[0].children.values():
            self._nodes[nxt].fail = 0
            queue.append(nxt)

        while queue:
            curr = queue.popleft()
            for ch, nxt in self._nodes[curr].children.items():
                fail = self._nodes[curr].fail
                while fail != 0 and ch not in self._nodes[fail].children:
                    fail = self._nodes[fail].fail
                self._nodes[nxt].fail = self._nodes[fail].children.get(ch, 0)
                if self._nodes[self._nodes[nxt].fail].outputs:
                    self._nodes[nxt].outputs.extend(self._nodes[self._nodes[nxt].fail].outputs)
                queue.append(nxt)

    def find_all(self, text: str) -> list[tuple[int, int, str, str]]:
        """Return (start_idx, end_idx, matched_pattern, label) with word boundaries."""
        lowered = text.lower()
        n = len(lowered)
        state = 0
        hits: list[tuple[int, int, str, str]] = []
        for idx, ch in enumerate(lowered):
            while state != 0 and ch not in self._nodes[state].children:
                state = self._nodes[state].fail
            state = self._nodes[state].children.get(ch, 0)
            for pat, label in self._nodes[state].outputs:
                start = idx - len(pat) + 1
                end = idx + 1
                left_ok = start == 0 or not lowered[start - 1].isalnum()
                right_ok = end == n or not lowered[end].isalnum()
                if left_ok and right_ok:
                    hits.append((start, end, text[start:end], label))
        # Deduplicate overlapping hits keeping longest match first
        hits.sort(key=lambda h: (h[0], -(h[1] - h[0])))
        filtered: list[tuple[int, int, str, str]] = []
        last_end = -1
        for h in hits:
            if h[0] >= last_end:
                filtered.append(h)
                last_end = h[1]
        return filtered

