# ASR shard runtime diagnostics

`L0_Unit_Tests_GPU_ASR_2.sh` enables `tests.asr_runtime_plugin` and pytest's
`faulthandler_timeout=60`. These diagnostics keep evidence in the job log when the
outer command timeout prevents pytest from printing its final duration table.
They do not change the test selection, model fixtures, assertions or timeouts.

- `ASR runtime:` reports PyTorch intra-op and inter-op thread counts, the OMP/MKL
  settings, CPU affinity count and readable cgroup CPU limits. An unavailable
  limit is `null`. The plugin does not initialize CUDA or change thread settings.
- `ASR timing:` reports fixture setups and test setup, call or teardown phases
  that take at least one second. Failed phases are reported regardless of duration,
  with their traceback printed immediately. Intentional fixture skips and xfails
  keep the `skipped` outcome. Fixture and phase times overlap;
  do not add them together. Fixture time includes its setup, not its dependencies.
- A test taking more than 60 seconds, including setup and teardown, gets one
  Python thread stack dump from pytest's faulthandler plugin. This diagnostic
  does not terminate the test.
  The existing per-test and command timeouts still apply.

For a slow checkpoint fixture, use the stack dump to distinguish archive reading
or extraction from model construction, checkpoint loading and device operations.
For a slow call, inspect the named test and the active decoding or compilation
stack. Completed phase timings alone do not identify which operation was slow.
A native operation can also block below the Python frame shown in the dump.

Compare the same commit, image, selected test IDs and cache state before changing
a thread setting or model setup. Measure repeated controls to separate the change
from runtime noise. Passing on rerun does not identify a cache or thread problem.
The final pytest report remains authoritative for pass, failure and skip results.

## Checkpoint extraction

Checkpoint extraction keeps the same contents, selected members and path/link
validation for local and Multi-Storage Client restores. Corrupt payloads still
raise an error. A full ASR shard run is needed to measure the effect on its
runtime; a local archive-copy measurement does not characterize CI storage.
