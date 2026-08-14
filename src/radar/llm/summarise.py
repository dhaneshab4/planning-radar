"""Turning planning prose into a sentence a person can act on.

Real input, from the live feed:

    PROTECTED STRUCTURE: Sevona Ltd. intend to apply for planning permission
    for amendments to DCC Reg. Ref. 3421/24 consisting of modifications to the
    previously permitted change of use at basement level...

Most people cannot tell from that whether it affects them, which is the gap
this module closes. What it must not do is close the gap by inventing
specifics, because a confident wrong summary is worse than the original prose —
the original at least looks like something you should read carefully.

So generation is gated. The model writes a summary from the record and nothing
else; the groundedness checker verifies that every number and status claim
traces back to the record; and if verification fails the system falls back to a
deterministic template built from the structured fields. The fallback is plain
and slightly stilted, and it is always true.

That ordering matters. The alternative — return the LLM text with a warning —
puts the burden on a reader who has no way to check. A less fluent sentence is
a much smaller cost than a wrong one.
"""

from __future__ import annotations

import logging

import httpx

from radar.llm.groundedness import GroundednessResult, check
from radar.model import OBSERVATION_WINDOW_DAYS, Application

log = logging.getLogger("radar.summarise")

OLLAMA = "http://localhost:11434/api/chat"
#: The 3B is used rather than the 8B: this is rewriting, not reasoning, and at
#: 2.25 s/doc against 3.70 it is the difference between a usable page and a
#: slow one. The groundedness gate is what protects quality, not model size.
DEFAULT_MODEL = "llama3.2:3b"

SYSTEM_PROMPT = """\
You rewrite Irish planning application descriptions into plain English for \
local residents.

Write ONE sentence, at most 30 words, saying what is being proposed. Then, if \
relevant, ONE short sentence on anything a neighbour would care about \
(height, demolition, loss of a building, scale).

Absolute rules:
- Use ONLY facts in the record you are given. Invent nothing.
- Never state a number that is not in the record.
- Never say whether it was granted, refused or decided unless the record says so.
- No preamble, no "this application", no bullet points. Just the sentences.
- Plain words. Say "flats" not "apartment units", "knocking down" not "demolition".\
"""


def _record(app: Application) -> str:
    """The evidence block the model is allowed to read."""
    e = app.evidence()
    lines = [f"{k}: {v}" for k, v in e.items() if v not in (None, "")]
    return "\n".join(lines)


def template_summary(app: Application) -> str:
    """Deterministic fallback: true by construction, assembled from fields.

    Used when the model is unavailable or its output fails verification.
    """
    what = app.description.strip()
    if len(what) > 220:
        what = what[:217].rsplit(" ", 1)[0] + "..."
    parts = [f"{app.source} received an application for: {what}"]
    if app.residential_units:
        parts.append(f"It involves {app.residential_units} residential units.")
    if app.decision:
        parts.append(f"Recorded decision: {app.decision}.")
    return " ".join(parts)


class Summariser:
    """Generates a summary and refuses to return an unverified one."""

    def __init__(self, model: str = DEFAULT_MODEL, client: httpx.Client | None = None,
                 timeout: float = 120.0):
        self.model = model
        self._own = client is None
        self.client = client or httpx.Client(timeout=timeout)
        self.rejected = 0
        self.generated = 0

    def close(self):
        if self._own:
            self.client.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def summarise(self, app: Application, days_left: int | None = None
                  ) -> tuple[str, GroundednessResult | None, str]:
        """Return (text, groundedness, source).

        `source` is "model", "fallback:unverified" or "fallback:unavailable", so
        callers and evaluations can tell which path produced the text rather
        than having to guess from its style.
        """
        try:
            raw = self._generate(app)
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            log.warning("summariser unavailable (%s); using template", exc)
            return template_summary(app), None, "fallback:unavailable"

        self.generated += 1
        # The countdown is computed by this system, not read from the record,
        # so it is declared allowed rather than treated as an invention.
        allowed = {str(days_left), str(OBSERVATION_WINDOW_DAYS)} if days_left is not None \
            else {str(OBSERVATION_WINDOW_DAYS)}
        result = check(raw, app.evidence(), allowed_numbers=allowed)
        if not result.grounded:
            self.rejected += 1
            log.info("rejected summary for %s — %s", app.reference, result.reason)
            return template_summary(app), result, "fallback:unverified"
        return raw, result, "model"

    def _generate(self, app: Application) -> str:
        payload = {
            "model": self.model,
            "stream": False,
            # Low but not zero: at exactly 0 the 3B repeats the source wording
            # almost verbatim, which defeats the purpose of rewriting it.
            "options": {"temperature": 0.2, "num_predict": 120},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": _record(app)},
            ],
        }
        r = self.client.post(OLLAMA, json=payload)
        r.raise_for_status()
        return " ".join(r.json()["message"]["content"].split()).strip()
