"""Show or update saved preferences, set timed overrides, or preview one request."""

import argparse
import asyncio
import json
import sqlite3
from typing import get_args

from redis.exceptions import RedisError

from app.rag.overrides import clear_temporary, effective_preferences, set_temporary
from app.rag.preferences import AnswerPreferences, Language, Length, preferences


async def run(args: argparse.Namespace) -> dict:
    changes = AnswerPreferences(language=args.language, length=args.length)
    if args.effective:
        result = await effective_preferences(args.user, changes)
    elif args.ttl is not None:
        await set_temporary(args.user, changes, args.ttl)
        return {
            "temporary": changes.model_dump(exclude_none=True),
            "ttl_seconds": args.ttl,
        }
    elif args.clear_temporary:
        if args.language or args.length:
            raise ValueError("Use --clear-temporary separately from preference updates")
        await clear_temporary(args.user)
        return {"temporary": {}}
    else:
        result = await preferences(
            args.user, language=args.language, length=args.length, clear=args.clear
        )
    return result.model_dump(exclude_none=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user", required=True, help="Local profile ID")
    parser.add_argument("--language", choices=get_args(Language))
    parser.add_argument("--length", choices=get_args(Length))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--clear", action="store_true", help="Clear saved preferences only"
    )
    mode.add_argument(
        "--ttl",
        type=int,
        metavar="SECONDS",
        help="Store supplied fields temporarily in Redis",
    )
    mode.add_argument(
        "--clear-temporary", action="store_true", help="Remove only the timed overrides"
    )
    mode.add_argument(
        "--effective",
        action="store_true",
        help="Preview the result with any supplied request flags, without saving",
    )
    args = parser.parse_args()
    try:
        result = asyncio.run(run(args))
    except ValueError as exc:
        parser.error(str(exc))
    except RedisError:
        raise SystemExit(
            "Redis could not confirm the temporary preference update."
        ) from None
    except sqlite3.Error, OSError:
        raise SystemExit("Check the preference database in ~/.agentforge.") from None
    print(json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    main()
