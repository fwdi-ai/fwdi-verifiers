"""Enterprise Pack 1: deterministic statutory article & precedent grounding verifier (ENG-9289)."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from typing import Any

from fwdi_verifiers.core import ScoreResult, TaskItem

# Optional CitationAudit-compatible callback: (candidate_output, required_citations, forbidden_citations)
# -> (grounded_citations, hallucinated_citations)
CitationAuditorFn = Callable[[str, list[str], list[str]], tuple[list[str], list[str]]]


def _normalize_citation_token(text: str) -> str:
    """Normalize whitespace and punctuation variants (Art. 422 / Art 422 / 15 U.S.C. § 78j)."""
    text = re.sub(r"\b(Art|Sec)\.(?=\s|$)", r"\1", text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", text.strip()).casefold()


class LegalCitationVerifier:
    """Deterministic statutory article & precedent grounding verifier with optional CitationAudit adapter."""

    def __init__(self, *, citation_auditor: CitationAuditorFn | None = None) -> None:
        self._citation_auditor = citation_auditor

    @staticmethod
    def _contains_citation(text: str, citation: str) -> bool:
        cleaned = _normalize_citation_token(citation)
        if not cleaned:
            return False
        # A trailing sentence stop is fine. A dotted sub-section is not the parent citation.
        return re.search(rf"(?<!\w){re.escape(cleaned)}(?!\w|\.\d)", _normalize_citation_token(text)) is not None

    def score(self, task: TaskItem, candidate_output: str, metadata: Mapping[str, Any] | None = None) -> ScoreResult:
        required_citations = [str(c) for c in task.expected_signals.get("required_citations", [])]
        forbidden_citations = [str(c) for c in task.expected_signals.get("forbidden_citations", [])]
        auditor = self._citation_auditor
        if auditor is not None:
            verified, hallucinated = auditor(candidate_output, required_citations, forbidden_citations)
            found = [c for c in required_citations if c in verified]
        else:
            found = [c for c in required_citations if self._contains_citation(candidate_output, c)]
            hallucinated = [c for c in forbidden_citations if self._contains_citation(candidate_output, c)]
        recall = (len(found) / len(required_citations)) if required_citations else 1.0
        clean = len(hallucinated) == 0
        reward = round(recall if clean else 0.0, 4)
        passed = clean and recall >= 1.0
        return ScoreResult(
            reward=reward,
            passed=passed,
            checks={
                "all_required_citations_grounded": recall >= 1.0,
                "zero_forbidden_citations": clean,
                "external_auditor_used": auditor is not None,
            },
            diagnostics=f"found={len(found)}/{len(required_citations)} hallucinated={len(hallucinated)}",
        )
