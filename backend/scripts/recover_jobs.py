"""Safe, dry-run-first CLI helper for inspecting or recovering interrupted leases and provider failures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import get_settings  # noqa: E402
from app.db import Database  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect stale running leases and recoverable failed jobs (defaults to read-only dry-run)."
    )
    parser.add_argument(
        "--db",
        type=str,
        default=None,
        help="Path to SQLite database (defaults to configured DB_PATH).",
    )
    parser.add_argument(
        "--legacy-grace-seconds",
        type=int,
        default=300,
        help="Seconds before legacy running jobs without lease_expires_at are considered stale.",
    )
    parser.add_argument(
        "--execute-stale-recovery",
        action="store_true",
        help="Apply stale running lease recovery (never resets active non-expired leases or failed jobs automatically).",
    )
    args = parser.parse_args()

    settings = get_settings()
    db_path = Path(args.db) if args.db else settings.resolve_path(settings.db_path)
    if not db_path.exists():
        print(json.dumps({"error": f"Database not found: {db_path}"}))
        return 1

    db = Database(db_path)
    if args.execute_stale_recovery:
        db.init_schema()
        result = db.recover_stale_running_jobs(
            legacy_grace_seconds=args.legacy_grace_seconds,
            dry_run=False,
        )
    else:
        # Pure read-only dry run against migrated or legacy SQLite DB
        result = db.get_recovery_dry_run_report(
            legacy_grace_seconds=args.legacy_grace_seconds,
            read_only=True,
        )

    print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
