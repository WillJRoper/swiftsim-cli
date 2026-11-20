Tasks (``analyse task-counts``, ``analyse task-plots``)
=======================================================

Task counts
-----------

.. code-block:: bash

   swift-cli analyse task-counts swift.log --tasks self pair --steps 10 100

Plots the ``engine_print_task_counts`` output (SWIFT run with ``-v 1``) per
step. The total is SWIFT's ``System total`` (all ranks) when it is printed,
otherwise the sum of each rank's total; the per-type counts are the tasks
that run (skipped tasks are one ``skipped (any type)`` row; types that
never ran are left out of the summary). Each step uses the last block each
rank printed, except FOF task lists (``engine_fof`` prints its own, e.g.
at a snapshot). The per-type plot gives the largest types the first
colours and lists them first. A log with
only some ranks' counts (typically rank 0 of an MPI run) gives a warning,
and the axis labels say "(rank 0 only)". Unknown ``--tasks`` names are
errors. Logs of zoom builds that also print "zoom task counts" and
"background task counts" get Zoom and Background columns in the summary:
each type's total over the steps for tasks whose first cell is a zoom or a
background cell (buffer cells and tasks without a cell are in neither).

Task plots
----------

.. code-block:: bash

   # Task-debug (-y) timings, optionally with the threadpool (-Y) dump above
   swift-cli analyse task-plots thread_info-step64.dat \
       --threadpool threadpool_info-step64.dat \
       --tasks pair/force self/force --activity-plot
   swift-cli analyse task-plots thread_info_MPI-step64.dat --rank 0 --c-type zoom

Needs SWIFT configured with ``--enable-task-debugging`` and run with
``-y N`` (and, for ``--threadpool``, ``--enable-threadpool-debugging`` and
``-Y N``). Every ``task_dump_all`` layout is read: upstream 11-column
(non-MPI) and 13-column (MPI) dumps, older zoom 17-column MPI rows, and
zoom 19/21-column dumps. The cell filters (``--c-type``, ``--ci-subtype``,
..., by name or index) need a 19/21-column dump.

Task, subtype and cell-type names are parsed from the SWIFT source
(``src/task.c``, ``src/cell.h``) of the active profile's checkout, or of
``--swift-src DIR``, and cached per profile. Without a source tree,
built-in tables are used with a warning; indices outside the tables warn
and show as ``unknown_N``. The dump does not record its SWIFT version, and
task types are often added or reordered, so names from another version
give plausible but wrong labels. A subtype on a task type other than
self, pair, sub_self, sub_pair, send, recv, pack or unpack is the
telltale, and gives a warning. Pass the run's log with ``--log LOG``: the
names are then read at the log's ``Revision:`` (``git show``, the
checkout is not touched), like ``analyse log`` matches its timers, unless
the log is from a ``-dirty`` build of the checkout's HEAD (then the working
tree is used). If the clone lacks that revision (e.g. a fork's commit) it
warns and uses the working tree; ``--swift-src`` with a clone that has it
fixes that. A dump whose last line was cut off (a killed run)
is read without that line, with a warning. Unknown ``--tasks`` labels or cell names are
errors listing the valid names, and ranks with no matching task are
skipped with a warning. All ranks share one time window (by default the
longest step in the dump headers; ``--limit``, ``--mintic``).
