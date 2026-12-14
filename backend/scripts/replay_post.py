"""CLI script to load sample fixtures or replay analysis on one post for debugging."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import get_settings
from app.containment import AnalysisDispatchBlockedError
from app.db import AnalysisOwnershipConflictError, Database, StaleLeaseError
from app.logging_setup import setup_logging
from app.models import PostCaptureRequest
from app.pipeline.runner import run_post_analysis, run_post_analysis_batch
from app.providers.router import ProviderRouter


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay analysis on a single post or load sample fixtures.")
    parser.add_argument("--post-id", help="Post ID to replay analysis on.")
    parser.add_argument("--load-fixtures", action="store_true", help="Load sample_posts.json into DB.")
    parser.add_argument("--analyze-all", action="store_true", help="Analyze all loaded fixture posts immediately.")
    parser.add_argument("--provider", help="Override LLM_PROVIDER (e.g. mock, gemini, ollama, auto).")
    args = parser.parse_args()

    settings = get_settings()
    if args.provider:
        settings.llm_provider = args.provider
    setup_logging(settings.log_level)

    db = Database(settings.resolve_path(settings.db_path))
    db.init_schema()
    router = ProviderRouter(settings=settings, db=db)

    if args.load_fixtures:
        fixture_path = BACKEND_DIR / "fixtures" / "sample_posts.json"
        items = json.loads(fixture_path.read_text(encoding="utf-8"))
        loaded_ids: list[str] = []
        for item in items:
            post, _ = db.upsert_captured_post(PostCaptureRequest(**item))
            loaded_ids.append(post["id"])
            print(f"Loaded fixture post: {post['id']} ({post['url']})")
        if args.analyze_all:
            try:
                results = run_post_analysis_batch(db, settings, router, loaded_ids, job_type="fixture_analysis")
            except AnalysisDispatchBlockedError as exc:
                print(json.dumps({"error": str(exc), "state": exc.state}, indent=2))
                return 2
            except (AnalysisOwnershipConflictError, StaleLeaseError) as exc:
                print(json.dumps({"error": str(exc), "code": "analysis_in_progress"}, indent=2))
                return 3
            for res in results:
                print(
                    json.dumps(
                        {
                            "id": res["id"],
                            "status": res["status"],
                            "confidence": res["confidence"],
                            "signals_mismatch": res["signals_mismatch"],
                            "suggested_collection": res["suggested_collection"],
                            "fact_check_status": res["fact_check_status"],
                        },
                        indent=2,
                    )
                )

    if args.post_id:
        try:
            res = run_post_analysis(db, settings, router, args.post_id, direct_job_type="reanalyze")
        except AnalysisDispatchBlockedError as exc:
            print(json.dumps({"error": str(exc), "state": exc.state}, indent=2))
            return 2
        except (AnalysisOwnershipConflictError, StaleLeaseError) as exc:
            print(json.dumps({"error": str(exc), "code": "analysis_in_progress"}, indent=2))
            return 3
        print(json.dumps(res, indent=2, default=str))

    if not args.load_fixtures and not args.post_id:
        parser.print_help()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
