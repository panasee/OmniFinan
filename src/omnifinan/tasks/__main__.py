"""Read plans from UTF-8 files or stdin and emit a single JSON document."""

import argparse
import json
import sys
from pathlib import Path

from . import TaskError, run, schema, validate


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, json.dumps({"code": "invalid_arguments", "reason": message}) + "\n")


def _unique(pairs):
    record = dict(pairs)
    if len(record) != len(pairs):
        raise ValueError("Duplicate JSON object key")
    return record


def main(argv=None) -> int:
    parser = _Parser(prog="python -m omnifinan.tasks")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("schema").add_argument("call", nargs="?")
    for command in ("validate", "run"):
        sub = commands.add_parser(command)
        sub.add_argument("plan", nargs="?", default="-", help="UTF-8 plan file or - for stdin")
        if command == "run":
            sub.add_argument("--limit", type=int, default=5)
            sub.add_argument("--cache", type=Path)
            sub.add_argument("--cache-only", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "schema":
            output = schema(args.call)
        else:
            raw = sys.stdin.buffer.read() if args.plan == "-" else Path(args.plan).read_bytes()
            plan = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique)
            if args.command == "validate":
                output = {"steps": validate(plan)}
            else:
                output = run(
                    plan, limit=args.limit, cache=args.cache, cache_only=args.cache_only
                ).report
    except (OSError, ValueError) as exc:
        error = (
            exc.as_dict()
            if isinstance(exc, TaskError)
            else {"code": "invalid_input", "reason": str(exc)}
        )
        print(json.dumps(error, allow_nan=False), file=sys.stderr)
        return 1
    print(json.dumps(output, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
