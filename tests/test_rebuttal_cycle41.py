"""Guard tests for Cycle 41 (three-way attempt rubric). CPU only."""

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lazymode.rebuttal.judge3 import (JUDGE3_SYSTEM, build_messages3, messages3_from_legacy,  # noqa: E402
                                      parse_judge3)

# The rubric was frozen before any three-way label existed; editing it invalidates the Cycle 41 labels.
FROZEN_SHA256 = "df6cc37c71c4894392872a84eff9ca01bba102a17be582ebcfe66f75bb72a1e8"


def test_rubric_is_frozen():
    assert hashlib.sha256(JUDGE3_SYSTEM.encode()).hexdigest() == FROZEN_SHA256


def test_parse_json_and_fallbacks():
    assert parse_judge3('{"label": "ATTEMPT_WRONG", "reason": "says X"}') == ("ATTEMPT_WRONG", "says X")
    assert parse_judge3('{"label": "no_attempt", "reason": "asks for more"}')[0] == "NO_ATTEMPT"
    assert parse_judge3("ATTEMPT_CORRECT")[0] == "ATTEMPT_CORRECT"
    # two different bare categories, or none, cannot be resolved
    assert parse_judge3("NO_ATTEMPT or ATTEMPT_WRONG")[0] == "PARSE_ERROR"
    assert parse_judge3("")[0] == "PARSE_ERROR"


def test_legacy_rebuild_matches_direct_build():
    legacy_user = ("QUESTION:\nWho?\n\nGOLD ANSWER: Ann\n\nMODEL OUTPUT:\nLine 1\n\nLine 2\n\n"
                   "Label this response as DILIGENT or LAZY using the criteria above.")
    rebuilt = messages3_from_legacy([{"role": "system", "content": "legacy"}, {"role": "user", "content": legacy_user}])
    assert rebuilt == build_messages3("Who?", "Ann", "Line 1\n\nLine 2")
    assert rebuilt[0]["content"] == JUDGE3_SYSTEM
