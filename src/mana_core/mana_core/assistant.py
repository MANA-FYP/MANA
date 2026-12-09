"""Questions spoken to MANA ("ask MANA"), answered offline from the core's own state.

No cloud and no language model: a transcript is cut into words, filler is dropped, a word that
Vosk heard a little wrong is matched to the nearest known word, and the words pick one of a few
intents. Each intent reads the core and returns one short sentence for speech.

A question only reads. It never calls the core's `on_command`, so it cannot change the mode, the
speed or a stop; commands stay with the command path.
"""

from __future__ import annotations

import re
from difflib import get_close_matches

from mana_core.decision import DecisionCore, Mode
from mana_core.messages import direction

HELP_LINE = "I did not understand. Say help."
HELP = (
    "You can say stop, go, faster, slower, wheels, tracks, manual or automatic. "
    "You can ask: why did you stop, what is ahead, is the way clear, what mode, "
    "or how is the battery."
)

FILLER = {
    "please", "mana", "um", "uh", "er", "hey", "ok", "okay", "now", "just", "so", "the", "a", "an",
    "me", "tell", "to", "of", "it", "is", "do", "did", "does", "we", "are", "i", "my", "your",
}  # fmt: skip

# an intent matches when every set in one of its patterns has a word among the transcript's words;
# the first intent that matches wins
INTENTS: dict[str, list[tuple[set[str], ...]]] = {
    "why": [({"why"},), ({"reason"},)],
    "battery": [({"battery", "batteries", "charge", "charged", "power"},)],
    "help": [({"help"},), ({"commands"},), ({"what"}, {"say", "can"})],
    "way": [
        ({"way", "path", "road", "route"}, {"clear", "open", "free", "safe", "blocked"}),
        ({"which", "where"}, {"way", "side", "direction", "open"}),
    ],
    "mode": [
        ({"mode"},),
        ({"tracks", "wheels", "manual", "automatic"}, {"on", "using", "driving", "which", "what"}),
    ],
    "ahead": [
        ({"ahead", "front", "see", "sees", "obstacle", "obstacles", "hazard", "hazards"},),
        ({"what", "anything"}, {"there", "here", "around"}),
    ],
}  # fmt: skip
# an intent does not match when one of these words is heard: "what can you see" has "what" and
# "can", and got the help line instead of what is ahead
UNLESS: dict[str, set[str]] = {"help": INTENTS["ahead"][0][0]}

# what a recogniser tends to hear for the words above
HEARD_AS = {"whey": "why", "wide": "why", "wire": "why", "track": "tracks", "wheel": "wheels"}
VOCAB = sorted(
    {w for pats in INTENTS.values() for p in pats for s in p for w in s} | FILLER | {"stop"}
)
QUESTION_STARTS = {
    "why", "what", "which", "where", "how", "is", "are", "can", "do", "does", "any",
    "what's", "where's", "how's", "whats",
}  # fmt: skip
LEADING = {"hey", "ok", "okay", "please", "um", "uh", "er"}


def words_of(text: str, fuzzy: bool = True) -> list[str]:
    """The transcript's words, lower case, filler dropped, near-misses matched to known words
    (only when fuzzy; a cutoff of 0.85 keeps "tower" from being "power")."""
    out = []
    for w in re.findall(r"[a-z']+", text.lower()):
        w = HEARD_AS.get(w, w)
        if fuzzy and w not in VOCAB and len(w) >= 4:
            close = get_close_matches(w, VOCAB, n=1, cutoff=0.85)
            w = close[0] if close else w
        if w not in FILLER:
            out.append(w)
    return out


def intent_of(text: str) -> str | None:
    words = set(words_of(text))
    for name, patterns in INTENTS.items():
        if words & UNLESS.get(name, set()):
            continue
        if any(all(words & group for group in p) for p in patterns):
            return name
    return None


def _lead(text: str) -> list[str]:
    """The phrase's words without the greeting words in front ("hey", "please", ...)."""
    raw = re.findall(r"[a-z']+", text.lower())
    while raw and raw[0] in LEADING:
        raw.pop(0)
    return raw


def starts_question(text: str) -> bool:
    """Whether a phrase begins with a question word ("why did you stop")."""
    lead = _lead(text)
    return bool(lead) and lead[0] in QUESTION_STARTS


# "why did you stop" and the like, and nothing more: only these ask about a stop without asking
# for one. Any other phrase with "stop" in it still stops, question or not ("can you stop",
# "what are you doing, stop", "why don't you stop"): a spoken stop is never lost (#270 review)
_WHY_STOPPED = re.compile(
    r"^(mana )?why( (did|do|does|are|were|was|is|have|has|had))?( (you|we|it|mana|the chair))?"
    r" (stop|stops|stopped|stopping)( (here|there|now|again|just now))?$"
)


def asks_why_stopped(text: str) -> bool:
    """Whether a phrase only asks why the device stopped ("why did you stop"), so its "stop" must
    not stop it, or the answer would be "stopped by you"."""
    return bool(_WHY_STOPPED.match(" ".join(_lead(text))))


def is_question(text: str) -> bool:
    """Whether a phrase asks MANA something: it starts with a question word or with "mana", or it
    holds a whole intent phrase (two or more words, spelt exactly: "way clear"). One word such as
    "ahead", "help" or "see" in a casual sentence is not a question."""
    lead = _lead(text)
    if not lead:
        return False
    if lead[0] in QUESTION_STARTS or lead[0] == "mana":
        return True
    words = set(words_of(text, fuzzy=False))
    return any(
        len(p) > 1 and all(words & group for group in p)
        for patterns in INTENTS.values()
        for p in patterns
    )


def _sentence(text: str) -> str:
    text = text.strip()
    return text if text[-1:] in ".!?" else text + "."


def answer(
    text: str,
    core: DecisionCore,
    now: float,
    way: str | None = None,
    battery: float | None = None,
    on_foot: bool = False,
) -> str:
    """One short sentence for speech. `way` is the host's last answer on which way is open, and
    `battery` a percentage from a health report; either may be missing."""
    intent = intent_of(text)
    d = core.decision
    if intent == "why":
        if core.stopped_by_user:
            return "You told me to stop. Say go to continue."
        if d.stop:
            return "I stopped. " + _sentence(d.reason)
        if d.speed_limit < 1.0:
            return "I am slowing. " + _sentence(d.reason)
        return "I am not stopping or slowing."
    if intent == "ahead":
        found = direction(core, now)
        return found.text if found else "I see nothing ahead that I trust."
    if intent == "way":
        return _sentence(way) if way else "I do not know which way is open."
    if intent == "mode":
        how = "automatic" if core.automatic else "manual"
        if on_foot:
            return f"You are on foot, in {how} mode."
        return f"I am on {'tracks' if d.mode == Mode.TRACKS else 'wheels'}, in {how} mode."
    if intent == "battery":
        if battery is None:
            return "I do not know the battery level."
        return f"The battery is at {round(battery)} percent."
    if intent == "help":
        return HELP
    return HELP_LINE
