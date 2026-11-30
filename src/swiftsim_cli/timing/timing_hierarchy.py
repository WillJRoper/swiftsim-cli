"""Aggregate per-step timer trees into call-path statistics and tables.

Every number here comes from the per-step trees of one MPI rank (ranks are
never summed). Times are aggregated by *call path* (the chain of timers
from the step down to the timer), so a function called from several places
gets one entry per caller. Each entry has:

* inclusive: the time the timer reported;
* exclusive: inclusive minus the time of the timers it contains.

Exclusive times of all entries add up to the timed part of the steps, so
they can be shown as shares of the step time; inclusive times of nested
entries overlap and cannot be summed.

The step time is the sum of the step-table wall-clock times of the steps
analysed. The top-level breakdown (the timers not contained in any other,
plus the untimed remainder) sums to 100% of it.

Timers of functions that cannot run inside ``engine_step`` (e.g. the task
dumps ``main`` does after a step) print between two step rows but are not
part of either step's wall-clock time; they are kept apart as "between
steps" and left out of the step trees and the step time.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path as FilePath

from swiftsim_cli.timing.log_scan import Record, Step
from swiftsim_cli.timing.timer_db import TimerDB
from swiftsim_cli.timing.timer_nesting import RULES, Node, build_tree
from swiftsim_cli.utilities.tables import create_ascii_table

UNTIMED = "untimed in step"

# Per-step coverage outside these bounds (percent) is reported.
COVERAGE_LOW = 90.0
COVERAGE_HIGH = 105.0

Path = tuple[str, ...]


@dataclass
class PathStats:
    """Statistics of one call path."""

    calls: int = 0
    inclusive: float = 0.0
    exclusive: float = 0.0
    max: float = 0.0
    steps: set[int] = field(default_factory=set)

    @property
    def mean(self) -> float:
        """Mean inclusive time per call (ms)."""
        return self.inclusive / self.calls if self.calls else 0.0

    def add(self, other: PathStats) -> None:
        """Accumulate another entry into this one."""
        self.calls += other.calls
        self.inclusive += other.inclusive
        self.exclusive += other.exclusive
        self.max = max(self.max, other.max)
        self.steps |= other.steps


@dataclass
class StepTree:
    """The timer tree of one rank in one step."""

    step: Step
    rank: int
    roots: list[Node]
    between: list[Record] = field(default_factory=list)
    rules: str = "source"

    @property
    def timed(self) -> float:
        """Time covered by the top-level timers (ms)."""
        return sum(r.inclusive for r in self.roots)

    @property
    def coverage(self) -> float | None:
        """Timed fraction of the step's wall-clock time (percent)."""
        wall = self.step.wallclock_ms
        return 100.0 * self.timed / wall if wall else None


def _off(tree: StepTree) -> float:
    """How far a step's coverage is from 100% (percent)."""
    return abs((tree.coverage or 100.0) - 100.0)


def build_step_trees(
    steps: list[Step], rank: int, db: TimerDB
) -> list[StepTree]:
    """Nest the records of one rank in each step.

    Outside initialisation, records of functions that cannot run inside a
    step, and top-level records ``main`` must have printed after the step
    (see :meth:`TimerDB.outside_step_root`), go to
    :attr:`StepTree.between` instead of the tree.

    A step whose top-level timers add up to more than
    :data:`COVERAGE_HIGH` percent of its wall-clock time has timers counted
    twice (the source is not the revision that wrote the log), so it is
    nested again with the looser rules of :func:`build_tree`, keeping the
    first set that brings it back under, else the one closest to 100%
    (:attr:`StepTree.rules`).
    """
    trees = []
    for step in steps:
        records = step.records.get(rank, [])
        in_step = step.kind != "init"
        best: StepTree | None = None
        for rules in RULES:
            # The looser rules also nest what the source puts outside a
            # step, when its timing puts it inside a timer of the step.
            strict = in_step and rules == "source"
            between = [
                r for r in records if strict and not db.in_step(r.function)
            ]
            roots = build_tree(
                [r for r in records if r not in between]
                if between
                else records,
                db,
                rules,
            )
            extra: list[Record] = []
            if in_step:
                kept: list[Node] = []
                for node in roots:
                    function = node.record.function
                    if db.outside_step_root(function) or not db.in_step(
                        function
                    ):
                        extra.append(node.record)
                        if not strict:
                            # It keeps none of the step's timers that
                            # the looser rules let it claim.
                            kept.extend(
                                c
                                for c in node.children
                                if db.in_step(c.record.function)
                            )
                    else:
                        kept.append(node)
                roots = kept
            tree = StepTree(step, rank, roots, between + extra, rules)
            if best is None or _off(tree) < _off(best):
                best = tree
            # Initialisation has no wall-clock time of its own to exceed.
            if not in_step or (best.coverage or 0.0) <= COVERAGE_HIGH:
                break
        assert best is not None
        trees.append(best)
    return trees


def select_steps(
    steps: list[Step],
    step_range: tuple[int, int] | None,
    kinds: tuple[str, ...] = ("step",),
) -> list[Step]:
    """Steps with a wall-clock time, optionally within a range.

    Args:
        steps: The scanned steps.
        step_range: Inclusive (first, last) step numbers, or None.
        kinds: Step kinds to keep; by default only clean steps (not
            initialisation, incomplete steps or steps after missing rows).
    """
    return [
        s
        for s in steps
        if s.kind in kinds
        and s.wallclock_ms
        and (step_range is None or step_range[0] <= s.number <= step_range[1])
    ]


@dataclass
class Hierarchy:
    """Call-path statistics of one rank over a set of steps.

    Attributes:
        rank: The MPI rank.
        paths: Statistics per call path.
        kinds: Timer key -> (function, kind).
        total: The denominator: summed wall-clock time of the steps (ms).
        n_steps: Number of steps aggregated.
        negative: Nodes whose children add up to more than 1% over them.
        between: Timers printed between steps, per key (not in ``paths``
            or the step time).
    """

    rank: int
    paths: dict[Path, PathStats]
    kinds: dict[str, tuple[str, str]]
    total: float
    n_steps: int
    negative: int = 0
    between: dict[str, PathStats] = field(default_factory=dict)
    _children: dict[Path, list[Path]] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        """Index the children of each path."""
        children: dict[Path, list[Path]] = defaultdict(list)
        for path in self.paths:
            children[path[:-1]].append(path)
        for kids in children.values():
            kids.sort(key=lambda p: -self.paths[p].inclusive)
        self._children = dict(children)

    def children(self, path: Path) -> list[Path]:
        """Child paths, largest inclusive time first."""
        return self._children.get(path, [])

    @property
    def timed(self) -> float:
        """Time covered by top-level timers (ms)."""
        return sum(self.paths[p].inclusive for p in self.children(()))

    @property
    def untimed(self) -> float:
        """Step time not covered by any timer (ms)."""
        return self.total - self.timed

    def percent(self, value: float) -> float:
        """Value as a percentage of the step time (0 if there is none)."""
        return 100.0 * value / self.total if self.total > 0 else 0.0

    def flat(self) -> list[tuple[str, PathStats, float]]:
        """Totals per timer, merged over call paths.

        Returns:
            (key, stats, outermost inclusive) per timer, largest exclusive
            time first. ``stats.inclusive`` sums every occurrence; the
            outermost inclusive counts a timer nested in itself once.
        """
        merged: dict[str, PathStats] = defaultdict(PathStats)
        outer: dict[str, float] = defaultdict(float)
        for path, stats in self.paths.items():
            merged[path[-1]].add(stats)
            if path[-1] not in path[:-1]:
                outer[path[-1]] += stats.inclusive
        return sorted(
            ((k, s, outer[k]) for k, s in merged.items()),
            key=lambda row: -row[1].exclusive,
        )

    def matches(self, key: str, name: str) -> bool:
        """Whether a timer key is the timer called ``name``.

        ``name`` may be a key or the name of a function with a function
        timer.
        """
        function, kind = self.kinds.get(key, ("", ""))
        return key == name or (function == name and kind == "function")

    def known(self, name: str) -> bool:
        """Whether any timer in the hierarchy matches ``name``."""
        return any(self.matches(key, name) for key in self.kinds)

    def merged_subtree(
        self, name: str
    ) -> tuple[dict[Path, PathStats], dict[str, PathStats]]:
        """Merge every subtree rooted at a timer, whatever its callers.

        Returns:
            (subtree, callers): statistics per path relative to the timer
            (the timer itself is ``(name,)``), and per caller ("<step>" for
            top level).
        """
        subtree: dict[Path, PathStats] = defaultdict(PathStats)
        callers: dict[str, PathStats] = defaultdict(PathStats)
        for path, stats in self.paths.items():
            index = next(
                (i for i, k in enumerate(path) if self.matches(k, name)), None
            )
            if index is None:
                continue
            rel = (name, *path[index + 1 :])
            subtree[rel].add(stats)
            if len(rel) == 1:
                caller = path[index - 1] if index else "<step>"
                callers[caller].add(stats)
        return dict(subtree), dict(callers)


def aggregate(trees: list[StepTree], rank: int, total: float) -> Hierarchy:
    """Aggregate step trees into call-path statistics.

    Args:
        trees: The trees to aggregate (one rank).
        rank: The rank they belong to.
        total: The denominator for percentages (ms).
    """
    paths: dict[Path, PathStats] = defaultdict(PathStats)
    kinds: dict[str, tuple[str, str]] = {}
    negative = 0

    def walk(node: Node, parent: Path, step: int) -> None:
        nonlocal negative
        record = node.record
        path = (*parent, record.key)
        kinds.setdefault(record.key, (record.function, record.kind))
        stats = paths[path]
        stats.calls += 1
        stats.inclusive += record.ms
        exclusive = node.exclusive
        stats.exclusive += exclusive
        stats.max = max(stats.max, record.ms)
        stats.steps.add(step)
        if exclusive < -0.01 * record.ms:
            negative += 1
        for child in node.children:
            walk(child, path, step)

    between: dict[str, PathStats] = defaultdict(PathStats)
    for tree in trees:
        for root in tree.roots:
            walk(root, (), tree.step.number)
        for record in tree.between:
            stats = between[record.key]
            stats.calls += 1
            stats.inclusive += record.ms
            stats.max = max(stats.max, record.ms)
            stats.steps.add(tree.step.number)
    return Hierarchy(
        rank, dict(paths), kinds, total, len(trees), negative, dict(between)
    )


def hierarchy_for(
    steps: list[Step],
    rank: int,
    db: TimerDB,
    step_range: tuple[int, int] | None = None,
) -> Hierarchy:
    """Aggregated statistics of one rank over the selected steps."""
    selected = select_steps(steps, step_range)
    total = sum(s.wallclock_ms or 0.0 for s in selected)
    return aggregate(build_step_trees(selected, rank, db), rank, total)


def samples_by_key(trees: list[StepTree]) -> dict[str, list[float]]:
    """Per-call inclusive times of every timer in the trees."""
    samples: dict[str, list[float]] = defaultdict(list)
    stack = [node for tree in trees for node in tree.roots]
    while stack:
        node = stack.pop()
        samples[node.record.key].append(node.record.ms)
        stack.extend(node.children)
    return dict(samples)


# =============================================================================
# Tables
# =============================================================================


def _fmt(value: float) -> str:
    return f"{value:.1f}"


def _pct(value: float) -> str:
    return f"{value:.1f}%"


def top_level_table(h: Hierarchy, top_n: int, title: str) -> str:
    """Top-level timers plus the untimed remainder (sums to 100%).

    Times are in seconds once the total reaches a minute (ms otherwise).
    """
    scale, unit = (1000.0, "s") if h.total >= 60_000 else (1.0, "ms")

    def fmt(ms: float) -> str:
        return _fmt(ms / scale)

    headers = ["Timer", f"Time ({unit})", "% of step time", "Calls", "Steps"]
    rows = []
    kids = h.children(())
    for path in kids[:top_n]:
        s = h.paths[path]
        rows.append(
            [
                path[-1],
                fmt(s.inclusive),
                _pct(h.percent(s.inclusive)),
                s.calls,
                len(s.steps),
            ]
        )
    rest = kids[top_n:]
    if rest:
        rest_time = sum(h.paths[p].inclusive for p in rest)
        rows.append(
            [
                f"({len(rest)} other timers)",
                fmt(rest_time),
                _pct(h.percent(rest_time)),
                sum(h.paths[p].calls for p in rest),
                "",
            ]
        )
    rows.append([UNTIMED, fmt(h.untimed), _pct(h.percent(h.untimed)), "", ""])
    rows.append(["TOTAL", fmt(h.total), _pct(100.0 if h.total else 0), "", ""])
    return create_ascii_table(headers, rows, title)


def _tree_rows(
    h: Hierarchy,
    path: Path,
    parent_time: float,
    prefix: str | None,
    top_n: int,
    stats_of: dict[Path, PathStats],
    children_of: dict[Path, list[Path]],
    rows: list[list[object]],
) -> None:
    """Depth-first rows of a call tree, drawn with branch lines.

    ``prefix`` is the line art inherited from the ancestors; None for the
    top level, whose rows are flush left with no connector.
    """
    kids = children_of.get(path, [])
    shown = kids[:top_n]
    more = len(kids) > top_n
    for i, child in enumerate(shown):
        s = stats_of[child]
        last = i == len(shown) - 1 and not more
        if prefix is None:
            branch, sub = "", ""
        else:
            branch = prefix + ("└─ " if last else "├─ ")
            sub = prefix + ("   " if last else "│  ")
        rows.append(
            [
                branch + child[-1],
                _fmt(s.inclusive),
                _fmt(s.exclusive),
                _pct(100 * s.inclusive / parent_time if parent_time else 0),
                _pct(h.percent(s.inclusive)),
                s.calls,
                f"{s.mean:.2f}",
                _fmt(s.max),
            ]
        )
        _tree_rows(
            h,
            child,
            s.inclusive,
            sub,
            top_n,
            stats_of,
            children_of,
            rows,
        )
    if more:
        rest = sum(stats_of[p].inclusive for p in kids[top_n:])
        rows.append(
            [
                ("" if prefix is None else prefix + "└─ ")
                + f"({len(kids) - top_n} more)",
                _fmt(rest),
                "",
                _pct(100 * rest / parent_time if parent_time else 0),
                _pct(h.percent(rest)),
                "",
                "",
                "",
            ]
        )


_TREE_HEADERS = [
    "Timer",
    "Incl. (ms)",
    "Excl. (ms)",
    "% of parent",
    "% of step time",
    "Calls",
    "Mean (ms)",
    "Max (ms)",
]


def tree_table(h: Hierarchy, top_n: int, title: str) -> str:
    """The aggregated call tree (``top_n`` children per node)."""
    rows: list[list[object]] = []
    _tree_rows(h, (), h.total, None, top_n, h.paths, h._children, rows)
    return create_ascii_table(_TREE_HEADERS, rows, title)


def flat_table(h: Hierarchy, top_n: int, title: str) -> str:
    """Timers ranked by exclusive time, with inclusive alongside."""
    headers = [
        "Timer",
        "Excl. (ms)",
        "Excl. % of step",
        "Incl. (ms)*",
        "Incl. % of step*",
        "Calls",
        "Mean incl. (ms)",
    ]
    rows = [
        [
            key,
            _fmt(s.exclusive),
            _pct(h.percent(s.exclusive)),
            _fmt(outer),
            _pct(h.percent(outer)),
            s.calls,
            f"{s.mean:.2f}",
        ]
        for key, s, outer in h.flat()[:top_n]
    ]
    note = (
        "\n* Inclusive times contain nested timers and are not additive; "
        "exclusive times add up to the timed share of the step time."
    )
    return create_ascii_table(headers, rows, title) + note


def function_table(h: Hierarchy, name: str, top_n: int) -> str:
    """A timer's merged subtree over all its callers, with the callers."""
    subtree, callers = h.merged_subtree(name)
    root = subtree.get((name,), PathStats())
    lines = [
        f"{name}: {root.inclusive:.1f} ms in {root.calls} calls "
        f"({h.percent(root.inclusive):.1f}% of step time)"
    ]
    caller_rows = [
        [
            caller,
            s.calls,
            _fmt(s.inclusive),
            _pct(100 * s.inclusive / root.inclusive if root.inclusive else 0),
        ]
        for caller, s in sorted(callers.items(), key=lambda c: -c[1].inclusive)
    ]
    lines.append(
        create_ascii_table(
            ["Called from", "Calls", "Time (ms)", f"% of {name}"],
            caller_rows,
            f"CALLERS OF {name}",
        )
    )
    children: dict[Path, list[Path]] = defaultdict(list)
    for path in subtree:
        if len(path) > 1:
            children[path[:-1]].append(path)
    for kids in children.values():
        kids.sort(key=lambda p: -subtree[p].inclusive)
    rows: list[list[object]] = []
    _tree_rows(
        h, (name,), root.inclusive, None, top_n, subtree, children, rows
    )
    if rows:
        lines.append(
            create_ascii_table(
                _TREE_HEADERS, rows, f"INSIDE {name} (all callers merged)"
            )
        )
    return "\n".join(lines)


def rank_imbalance_table(hierarchies: dict[int, Hierarchy], top_n: int) -> str:
    """Exclusive time per timer across ranks: min, mean, max, imbalance."""
    per_key: dict[str, dict[int, float]] = defaultdict(dict)
    for rank, h in hierarchies.items():
        for key, s, _ in h.flat():
            per_key[key][rank] = s.exclusive
    ranks = sorted(hierarchies)
    rows = []
    for key, values in per_key.items():
        series = [values.get(r, 0.0) for r in ranks]
        mean = sum(series) / len(series)
        rows.append(
            (
                mean,
                [
                    key,
                    _fmt(min(series)),
                    _fmt(mean),
                    _fmt(max(series)),
                    f"{max(series) / mean:.2f}" if mean > 0 else "-",
                    f"{ranks[series.index(max(series))]}",
                ],
            )
        )
    rows.sort(key=lambda r: -r[0])
    return create_ascii_table(
        [
            "Timer (exclusive)",
            "Min (ms)",
            "Mean (ms)",
            "Max (ms)",
            "Max/mean",
            "Slowest rank",
        ],
        [r for _, r in rows[:top_n]],
        f"RANK IMBALANCE ({len(ranks)} ranks)",
    )


def between_steps_table(h: Hierarchy, top_n: int) -> str:
    """Timers printed between steps (not part of the step time)."""
    rows = [
        [key, _fmt(s.inclusive), s.calls, _fmt(s.max)]
        for key, s in sorted(h.between.items(), key=lambda b: -b[1].inclusive)
    ]
    return create_ascii_table(
        ["Timer", "Time (ms)", "Calls", "Max (ms)"],
        rows[:top_n],
        f"BETWEEN STEPS (rank {h.rank}; outside every step's wall-clock "
        "time, not counted above)",
    )


def coverage_outliers(trees: list[StepTree]) -> list[StepTree]:
    """Steps whose coverage is outside [COVERAGE_LOW, COVERAGE_HIGH]."""
    return [
        t
        for t in trees
        if t.coverage is not None
        and not COVERAGE_LOW <= t.coverage <= COVERAGE_HIGH
    ]


def _coverage_row(tree: StepTree) -> list[object]:
    wall = tree.step.wallclock_ms or 0.0
    top = max(tree.roots, key=lambda n: n.inclusive, default=None)
    return [
        tree.step.number,
        f"{wall:.3f}",
        f"{tree.timed:.3f}",
        f"{tree.coverage or 0.0:.1f}",
        f"{wall - tree.timed:.3f}",
        top.record.key if top else "",
    ]


_COVERAGE_HEADERS = [
    "Step",
    "Wall-clock (ms)",
    "Timed (ms)",
    "Coverage (%)",
    "Untimed (ms)",
    "Largest timer",
]


def write_coverage_csv(trees: list[StepTree], path: FilePath) -> FilePath:
    """Write the per-step coverage of every step to a CSV file."""
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(_COVERAGE_HEADERS)
        writer.writerows(_coverage_row(t) for t in trees)
    return path


def coverage_table(trees: list[StepTree], top_n: int) -> str:
    """The ``top_n`` steps whose coverage is furthest outside the bounds."""
    outliers = sorted(
        coverage_outliers(trees), key=lambda t: -abs((t.coverage or 0) - 100)
    )
    rank = trees[0].rank if trees else 0
    return create_ascii_table(
        _COVERAGE_HEADERS,
        [_coverage_row(t) for t in outliers[:top_n]],
        f"PER-STEP COVERAGE OUTLIERS (rank {rank}: {len(outliers)} of "
        f"{len(trees)} steps outside {COVERAGE_LOW:.0f}-"
        f"{COVERAGE_HIGH:.0f}%, worst first)",
    )
