# Profile test-suite performance

## Build the inventory

1. Select a successful complete CI run and record its source commit.
2. Download every unit and functional job log through authenticated repository access.
3. Extract each real pytest session's setup, call and teardown duration records.
4. Exclude captured-log replays while retaining independent sessions and device lanes.
5. Group records by complete parameterized test ID and rank their summed phase work.
6. Attach the inventory and run-specific analysis to the PR discussion or validation artifacts.

Include the source job, device lane and phase for every observation. Record source
changes between the measured revision and the revision under investigation.
Pytest rounds durations and omits small phases. Shared fixture setup belongs to
its first consumer, so a slow test's setup can serve several later tests.
Summed concurrent phase work is not elapsed time. Functional shell jobs without
pytest durations need separate elapsed-time records.

## Diagnose the cause

Profile checkpoint loading separately from inference, compilation and worker
startup. Count affected test IDs from actual consumers rather than filename
similarity. Record the invariant each test protects before changing its fixtures.
Keep pretrained quality, long-context, device, checkpoint and distributed checks.

For a controlled comparison, change one input and keep the dependency image,
resources, test selection and data fixed. Alternate comparison order and repeat
measurements to estimate variability. Record both successful and unsuccessful
experiments with their exact revisions. Constructor or algorithm diagnostics
must stay separate from complete native test results.

## Verify the workflow effect

Measure complete workflow start and finish times with matching test selection,
dependency images, runner resources and cache policy. Separate queue, build,
setup, execution and final aggregation. Repeat matched runs to estimate noise.
A faster subset or a reduction in summed phase work does not prove an
end-to-end speedup. Keep unvalidated coverage and missing assets explicit.
