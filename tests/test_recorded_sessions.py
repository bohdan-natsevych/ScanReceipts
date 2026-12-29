"""Corpus regression: replay every labelled recording and score it (ACC-1, ACC-6).

The windows these assertions run on live in `corpus/labels/<session-uuid>.json`, not
here, and `tools/debug/score_corpus.py` owns the rule that turns captures into recall,
duplicates and strays. Both are shared with the harness, so a number in this file and a
number on the harness table can never drift apart into meaning different things.

The budgets below are what the detector scores today. Raising a `hit` floor is the
point of a detection change; raising a `duplicates` or `strays` budget is a cost being
accepted, and belongs in the commit message of whatever change accepts it.

A green run on a machine without the recordings proves nothing: every case skips.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools" / "debug"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from score_corpus import load_labels, score_session  # noqa: E402
from session_replay import videos_root  # noqa: E402

pytestmark = pytest.mark.corpus

# uuid: (minimum receipts found, duplicate budget, stray budget)
BUDGETS = {
    "2026-12-28/4b1dff5b-c833-45f7-8f66-41f18e08c0db": (11, 0, 0),
}


@pytest.mark.parametrize("relative", sorted(BUDGETS))
def test_labelled_session_meets_its_budget(relative: str) -> None:
    root = videos_root() / relative
    if not root.exists():
        pytest.skip(f"{relative} is part of the local corpus")
    labels = load_labels(root)
    assert labels is not None, f"no labels for {relative}"

    minimum_hits, duplicate_budget, stray_budget = BUDGETS[relative]
    result = score_session(root)
    name = result["name"]

    assert result["hit"] >= minimum_hits, (
        f"{name} found {result['hit']}/{result['expected']} receipts, "
        f"expected at least {minimum_hits}; missed {', '.join(result['missed'])}"
    )
    assert len(result["duplicates"]) <= duplicate_budget, (
        f"{name} captured {len(result['duplicates'])} second copies "
        f"at {result['duplicates']}, budget {duplicate_budget}"
    )
    assert len(result["strays"]) <= stray_budget, (
        f"{name} captured {len(result['strays'])} frames matching no receipt "
        f"at {result['strays']}, budget {stray_budget}"
    )
