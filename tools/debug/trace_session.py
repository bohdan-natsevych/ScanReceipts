"""Print per-frame detector state over a time window of a recording.

This is the workhorse for "why was nothing captured here?" questions: it shows the
readings the capture rule decides on (motion, share of the view covered, sharpness,
paper brightness) and what it told the operator, for every fed frame.

    python tools/debug/trace_session.py 92495b7e --from 20 --to 34
    python tools/debug/trace_session.py 92495b7e --from 64 --to 80 --stride 2
"""

from __future__ import annotations

import argparse

from session_replay import find_session, replay


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session")
    parser.add_argument("--from", dest="start", type=float, default=0.0)
    parser.add_argument("--to", dest="end", type=float, default=float("inf"))
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()

    def on_frame(frame, metrics, candidate, _detector) -> None:
        if not args.start <= frame.offset <= args.end:
            return
        print(
            f"{frame.offset:6.2f} {metrics.state.value:20s}"
            f" motion={metrics.motion:5.3f} page={metrics.page_share:4.2f}"
            f" sharp={metrics.sharpness:6.0f} paper={metrics.paper_level:3.0f}"
            f" blown={metrics.overexposed:4.2f} photos={metrics.photos}"
            f" saved={'YES' if candidate is not None else '-'} {metrics.message}"
        )

    started_at, candidates = replay(
        find_session(args.session), args.stride, on_frame=on_frame
    )
    offsets = [round(item.timestamp - started_at, 2) for item in candidates]
    print(f"candidates n={len(offsets)} {offsets}")


if __name__ == "__main__":
    main()
