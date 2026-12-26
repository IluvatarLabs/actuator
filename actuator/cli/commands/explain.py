"""``actuator explain``: verify and render a run's, pipeline's, bundle's, or search's record."""

from __future__ import annotations

import json
import sys
from typing import Any

from actuator.audit import narrate
from actuator.audit.report import explained
from actuator.cli.commands import EXIT_REFUSED, record_refusal
from actuator.errors import ActuatorRefusal


def _integrity_refusal(subject: str, where: str) -> str:
    return (
        f"error: {subject}'s integrity check failed (see {where}): the record, or a file it "
        "points at, does not match the digest recorded for it or has none to check, so its "
        "verdict is not evidence of anything: do not treat its verdict as true or consume "
        "its artifact; restore the original files if they were changed, or run again into a new "
        "directory."
    )


def cmd_explain(args: Any) -> int:
    if args.as_json + args.as_md + args.as_plain > 1:
        raise ActuatorRefusal(
            "--json, --md and --plain are renderings of one explanation; pick one."
        )
    report, code = explained(args.run_dir)
    warning = [narrate.PLAIN_UNVERIFIED] if report.problems else []
    if args.as_plain:
        print("\n".join([*warning, *report.plain()]))
        shown = "the warning above"
    elif args.as_json:
        doc = report.brief() if report.kind == "run" else report.document
        print(json.dumps({**doc, "plain": [*warning, *report.plain()]}, indent=2, sort_keys=True))
        key = "'evidence'" if report.kind == "run" else "integrity_problems"
        shown = f"{key} in the emitted document"
    elif args.as_md:
        print("\n".join(report.markdown()))
        shown = f"the {'MISMATCH lines' if report.kind == 'search' else 'Evidence integrity section'} above"
    else:
        print("\n".join(report.text(verbose=args.verbose)))
        shown = "the MISMATCH lines above"
    if report.problems:
        refusal = _integrity_refusal(f"the {report.kind}", shown)
        print(refusal, file=sys.stderr)
        record_refusal(ActuatorRefusal(refusal))
        return EXIT_REFUSED
    return code
