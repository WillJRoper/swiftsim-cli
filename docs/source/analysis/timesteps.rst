Timesteps (``analyse timesteps``)
=================================

.. code-block:: bash

   # Timestep files (or logs) of two runs, in core-hours
   swift-cli analyse timesteps run1/timesteps.txt run2/timesteps.txt \
       -l run1 run2 --cores-per-run 64 128 --time-column redshift

Plots the cumulative wall-clock and dead time of each run against
``--time-column``. ``auto`` (the default) uses the scale factor if it varies
in every input and time otherwise (non-cosmological runs), with a note when
it falls back; ``step``, ``time``, ``scale-factor`` and ``redshift`` choose
explicitly. ``--cores-per-run N ...`` (MPI ranks x threads per rank, one
per run) turns the times into core-hours (with no values, each run's
cores are read from its timesteps header or its log's start-up line), and ``--match-runtimes`` trims
every run to the shortest x range. The runtime comparison table compares
the runs at the x value all of them reach (the lowest redshift, for
``redshift``); it is skipped, with a warning, when the x column is constant
or not monotonic.

Steps repeated after a restart replace the earlier rows ("N rows superseded
by a restart"); the earlier rows' wall-clock and dead time were still spent,
so they are added at the step the run restarted from and the cumulative
runtime and core-hours are what the run really cost. Malformed rows are counted and skipped (a last line cut off by a killed
run is named as such), and gaps in the step
sequence are warned about and break the plotted lines. The
``Dead time [ms]`` column is optional (older SWIFT versions). The plot is
``timesteps_analysis/timesteps_analysis.png``.
