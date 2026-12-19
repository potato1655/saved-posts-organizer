"""Deterministic mock provider for offline testing and Milestone 2/unit tests."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Callable

from app.providers.base import LLMProvider, LLMResponse


class MockProvider(LLMProvider):
    name = "mock"

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        image_paths: list[Path] | None = None,
        expect_json: bool = False,
        temperature: float = 0.2,
        preflight_check: Callable[[], None] | None = None,
    ) -> LLMResponse:
        if preflight_check is not None:
            preflight_check()
        lower = prompt.lower()

        if image_paths and not expect_json:
            names = ", ".join(p.name for p in image_paths)
            text = f"Visual summary of frame/image ({names}): clear foreground scene with readable overlay text."
            return LLMResponse(text=text, provider=self.name, model="mock-vision-1", tokens_used=45)

        if "evaluate claim" in lower:
            verdict = "disputed" if "old footage" in lower or "hoax" in lower or "debunk" in lower else "supported"
            if "unknown" in lower or "no results" in lower:
                verdict = "unverifiable"
            payload = {
                "verdict": verdict,
                "explanation": f"Mock assessment based on retrieved search snippets ({verdict}).",
            }
            return LLMResponse(
                text=json.dumps(payload),
                provider=self.name,
                model="mock-text-1",
                tokens_used=60,
                parsed_json=payload,
            )

        if expect_json:
            # Inspect ONLY the post content section, ignoring prompt template instructions
            content_section = prompt
            if "Post metadata:" in prompt:
                content_section = prompt.split("Post metadata:", 1)[1]
            if "Existing collections:" in content_section:
                content_section = content_section.split("Existing collections:", 1)[0]
            content_lower = content_section.lower()

            # Reconciliation JSON output
            mismatch = False
            mismatch_reason = None
            if ("old footage" in content_lower or "fake" in content_lower or "satire" in content_lower) and (
                "breaking" in content_lower or "today" in content_lower or "new" in content_lower
            ):
                mismatch = True
                mismatch_reason = "Top comments or OCR conflict with the caption's claim of being recent/real."
            elif "mismatch" in content_lower:
                mismatch = True
                mismatch_reason = "Visual/audio signals disagree with caption framing."

            content_type = "general"
            for ct in ("recipe", "news", "meme", "satire", "fitness", "tutorial", "opinion"):
                if ct in content_lower:
                    content_type = ct
                    break
            if "sourdough" in content_lower or "bake" in content_lower or "ingredients" in content_lower:
                content_type = "recipe"

            confidence = 0.86
            if "ambiguous" in content_lower or len(content_section.strip()) < 120:
                confidence = 0.42

            claims: list[str] = []
            # Simple heuristic to surface checkable claims from caption
            if (
                "percent" in content_lower
                or "%" in content_section
                or "study" in content_lower
                or "record" in content_lower
                or "breaking" in content_lower
            ):
                m = re.search(r"Caption:\s*(.+)", content_section)
                if m:
                    claims.append(m.group(1).strip()[:180])

            suggested = "Recipes" if content_type == "recipe" else "News & Claims" if claims else "General Saved"
            # Prefer matching existing collection listed in prompt against content_lower
            col_match = re.search(r"Existing collections:\s*([^\n]+)", prompt)
            if col_match:
                cols = [c.strip() for c in col_match.group(1).split(",") if c.strip() and c.strip().lower() != "none"]
                for col in cols:
                    if col.lower() in content_lower:
                        suggested = col
                        break

            payload = {
                "about": f"Post analyzed as {content_type}.",
                "content_type": content_type,
                "summary": f"Mock AI summary ({content_type}): synthesized from caption, comments, OCR, visuals, and audio.",
                "tags": [content_type, "saved-post"],
                "claims": claims,
                "why_saved": "Saved for future reference based on topic and user context.",
                "suggested_collection": suggested,
                "propose_new_collection": False,
                "confidence": confidence,
                "signals_mismatch": mismatch,
                "signals_mismatch_reason": mismatch_reason,
            }
            return LLMResponse(
                text=json.dumps(payload),
                provider=self.name,
                model="mock-reconcile-1",
                tokens_used=120,
                parsed_json=payload,
            )

        return LLMResponse(
            text="Mock text response.",
            provider=self.name,
            model="mock-text-1",
            tokens_used=30,
        )
