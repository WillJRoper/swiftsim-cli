Scaling (``analyse scaling``)
=============================

.. code-block:: bash

   swift-cli analyse scaling timers logs/*.log --steps 10 100 -p zoom
   swift-cli analyse scaling timers logs/*.log --rank-source all --swift-src ~/swiftsim
   swift-cli analyse scaling runtime logs/*.log

Both compare logs of runs of at least two sizes. The size is the MPI rank
count; when only the threads per rank differ (thread scaling, e.g. non-MPI
runs with different ``-t``) it is the thread count, and when both differ
it is the core count (ranks x threads). Thread counts come from SWIFT's
"with N ranks, M threads / rank" start-up line; logs without it scale by
ranks. The tables list each log's ranks and threads.
Summed times are only comparable over the same steps, so without
``--steps`` both use the steps every log covers (runs of a scaling test
usually stop at different steps, e.g. at a wall-clock limit) and a note
names the range; with ``--steps`` they warn when the logs' step counts
still differ by more than 1%. Both leave out step 0 and restart rows, like
``analyse log``.

``scaling timers`` uses the same per-step timer trees as
:doc:`analyse log <log>` (and the same timer database flags
``--swift-src``, ``--no-match-revision`` and ``--regenerate-db``), and plots
the timers whose exclusive time is at least ``--min-percent-threshold``
percent of the step time in at least one log (default: 5).
``--rank-source root`` (the default) uses rank 0; ``all`` uses the mean over
the ranks that printed timers (``-v 2`` logs). A "SCALING INPUTS" table
lists each log's ranks, steps, step time, timed share and unmatched timer
lines, and ``rank_imbalance_summary.txt`` gives each timer's max/mean over
ranks.

``scaling runtime`` uses the summed step-table wall-clock time.
