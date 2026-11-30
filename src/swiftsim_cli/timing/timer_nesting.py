"""Runtime call tree of the timers printed during one step.

A timer line is printed when its timer *ends*, so a timer's children are
printed before it. Records are walked in log order and each record R
claims earlier, still unclaimed records C (most recent first) when:

1. statically R can contain C: R is the function timer of F and C is an
   operation of F or C's function is reachable from F; or R is an
   operation of F and C's function is reachable from a call inside R's
   line range, or C is an operation of F lexically inside R. A record
   whose function is not in the source (a timer missing from the source
   revision used) can be contained by any function timer, and contain
   anything as a function timer; an unmatched operation of a known
   function can contain what that function reaches;
2. C ended no earlier than R started (allowing for the 0.1 s resolution
   of the elapsed times printed in the log);
3. claiming C would not make R's children add up to more than R.

Whatever is left unclaimed at the end of the step is a top-level timer
of the step. A function called from several places (e.g. engine_unskip
from engine_rebuild and engine_prepare) is attributed to the caller that
actually contained each call.

Condition 1 is only as good as the source: read at another revision than
the one that wrote the log, its call graph can lack a call, and the
callee's timer then stays at the top level next to the timer that
contained it (counted twice). ``build_tree`` therefore has two looser
rule sets for steps whose timers add up to more than the step took (see
``timing_hierarchy.build_step_trees``), in which a *function* timer R
also claims, whatever the source says:

* "timing": C when it ended clearly after R started (by more than the
  resolution of the elapsed times). Timers of one rank are properly
  nested in time, so this is certain;
* "fit": a C passing conditions 2 and 3 that the source places nowhere
  (it cannot be top level in a step and no later record can contain
  it). This can also take a short timer that ended just before R
  started.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from swiftsim_cli.timing.log_scan import Record
from swiftsim_cli.timing.timer_db import TimerDB

# Slack (s) on condition 2: elapsed times are printed to 0.1 s.
ELAPSED_TOLERANCE_S = 0.15
# Relative and absolute (ms) slack on condition 3 for rounding.
SUM_TOLERANCE = 0.02
SUM_TOLERANCE_MS = 0.5


@dataclass(eq=False, slots=True)
class Node:
    """A timer record and the records it contains."""

    record: Record
    children: list[Node] = field(default_factory=list)

    @property
    def inclusive(self) -> float:
        """Time reported by the timer (ms)."""
        return self.record.ms

    @property
    def exclusive(self) -> float:
        """Time not covered by the children (ms)."""
        return self.record.ms - sum(c.record.ms for c in self.children)


def can_contain(outer: Record, inner: Record, db: TimerDB) -> bool:
    """Whether the source allows ``inner`` to run inside ``outer``.

    Records the source cannot place (their function is not in it, or an
    unmatched line of a known function) fall back to looser rules, leaving
    the timing and sum conditions of :func:`build_tree` to decide.
    """
    if inner.function == outer.function:
        if outer.kind == "function":
            return inner.kind == "operation"
        return (
            inner.kind == "operation"
            and inner.timer is not None
            and outer.timer is not None
            and db.lexically_inside(inner.timer, outer.timer)
        )
    if not db.knows(inner.function) or not db.knows(outer.function):
        # Not in the source: any function timer may contain it.
        return outer.kind == "function"
    if outer.kind == "function" or outer.timer is None:
        # An unmatched operation can contain what its function reaches.
        return inner.function in db.reach(outer.function)
    return inner.function in db.op_reach(outer.timer)


RULES = ("source", "timing", "fit")


def build_tree(
    records: list[Record], db: TimerDB, rules: str = "source"
) -> list[Node]:
    """Nest one rank's records of one step.

    Args:
        records: The records in log order.
        db: Timer database providing the static rules.
        rules: "source", or the looser "timing" or "fit" (see the module
            docstring).

    Returns:
        The top-level nodes, in log order.
    """
    # Records the source can place: "fit" leaves them to that place.
    placed: set[int] = set()
    if rules == "fit":
        for i, inner in enumerate(records):
            if db.step_root(inner.function) or any(
                can_contain(outer, inner, db)
                and inner.elapsed
                >= outer.elapsed - outer.ms / 1000.0 - ELAPSED_TOLERANCE_S
                for outer in records[i + 1 :]
            ):
                placed.add(id(inner))
    pending: list[Node] = []
    for record in records:
        node = Node(record)
        start = record.elapsed - record.ms / 1000.0
        earliest = start - ELAPSED_TOLERANCE_S
        # Only a function timer spans one interval for certain.
        loose = rules != "source" and record.kind == "function"
        sure = earliest if rules == "fit" else start + ELAPSED_TOLERANCE_S
        limit = record.ms * (1 + SUM_TOLERANCE) + SUM_TOLERANCE_MS
        claimed: list[int] = []
        total = 0.0
        for i in range(len(pending) - 1, -1, -1):
            candidate = pending[i].record
            if candidate.elapsed < earliest:
                break
            if not (
                loose
                and candidate.elapsed >= sure
                and id(candidate) not in placed
            ) and not can_contain(record, candidate, db):
                continue
            if total + candidate.ms > limit:
                break
            total += candidate.ms
            claimed.append(i)
        if claimed:
            node.children = [pending[i] for i in reversed(claimed)]
            taken = set(claimed)
            pending = [p for i, p in enumerate(pending) if i not in taken]
        pending.append(node)
    return pending
