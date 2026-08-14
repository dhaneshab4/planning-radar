"""Command line entry point.

    python -m radar.cli "Rathmines, Dublin"
    python -m radar.cli "Galway city centre" --radius 3000 --plain
    python -m radar.cli --coords 53.3498,-6.2603

Summarisation is on by default and is the slow part — roughly two seconds per
application through a local model. `--plain` skips it and prints the councils'
own wording, which is the right choice when checking a lot of results quickly.

Every component degrades rather than failing: no risk model means deadlines
without probabilities, no ollama means the council's original text. The
deadline is the one thing that must always appear, because it is the one thing
with a legal consequence.
"""

from __future__ import annotations

import argparse
import logging
import sys

from radar.service import DEFAULT_RADIUS_M, Location, Radar


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="radar",
        description="What is being built near you, and how long you have to object.",
    )
    p.add_argument("address", nargs="?", help='e.g. "Rathmines, Dublin"')
    p.add_argument("--coords", help="lat,lon instead of an address")
    p.add_argument("--radius", type=int, default=DEFAULT_RADIUS_M, help="metres")
    p.add_argument("--limit", type=int, default=10, help="applications to show")
    p.add_argument(
        "--plain", action="store_true", help="skip summarisation; print the council's own wording"
    )
    p.add_argument(
        "--all",
        action="store_true",
        help="include applications whose observation window has closed",
    )
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)

    if not args.address and not args.coords:
        build_parser().print_help()
        return 2

    radar = Radar()
    if args.coords:
        try:
            lat, lon = (float(x) for x in args.coords.split(","))
        except ValueError:
            print("--coords must be 'lat,lon', e.g. 53.3498,-6.2603", file=sys.stderr)
            return 2
        location = Location(args.coords, lat, lon, f"{lat:.4f},{lon:.4f}", "coordinates")
        result = radar.at(location, radius_m=args.radius, only_open=not args.all)
    else:
        result = radar.search(args.address, radius_m=args.radius, only_open=not args.all)
        if result is None:
            print(f"Could not find a location for {args.address!r}.", file=sys.stderr)
            return 1

    print(result.headline())
    print()
    if not result.findings:
        return 0

    summariser = None
    if not args.plain:
        from radar.llm.summarise import Summariser

        summariser = Summariser()

    try:
        for finding in result.findings[: args.limit]:
            app = finding.application
            print(f"{app.reference} — {app.address}" if app.address else app.reference)

            if summariser is not None:
                text, _, source = summariser.summarise(app, days_left=finding.days_left)
                print(f"    {text}")
                # Say when the text is the council's rather than a rewrite, so
                # a stilted sentence is legible as a safety fallback and not as
                # a bad summary.
                if source.startswith("fallback"):
                    why = (
                        "could not be verified against the record"
                        if source.endswith("unverified")
                        else "summariser unavailable"
                    )
                    print(f"    [original wording — a generated summary {why}]")
            else:
                print(f"    {app.description[:220]}")

            facts = finding.facts_sentence()
            if facts:
                print(f"    What it is: {facts}")
            print(f"    {finding.deadline_sentence()}")
            if finding.risk:
                print(f"    {finding.risk.summary()}")
            source_line = f"    Source: {app.source}"
            if app.detail_url:
                source_line += f" — {app.detail_url}"
            print(source_line)
            print()
    finally:
        if summariser is not None:
            if summariser.generated:
                print(
                    f"[{summariser.generated - summariser.rejected}/{summariser.generated} "
                    f"generated summaries passed the groundedness check]"
                )
            summariser.close()

    remaining = len(result.findings) - args.limit
    if remaining > 0:
        print(f"... and {remaining} more. Use --limit to see them.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
