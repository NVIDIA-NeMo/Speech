# Test template

The test template keeps Docker's cached images when its data filesystem has at
least 100 GiB free. This threshold is a cleanup policy, not a disk reservation or a capacity guarantee.
If free space is lower, or the filesystem cannot be inspected, cleanup keeps the
24-hour age filter and the existing image-label exclusion. A pull-request event
uses its PR number in `label!=nemo.pr_number=<number>`. A push event, including a
PR mirror push, uses `label!=nemo.pr_number=0` because its payload has no pull
request number. Cleanup stays best effort; image-pull failures still fail the job.

The capacity check uses the Docker daemon's data filesystem rather than the
runner's filesystem. It prefers the requested image when cached locally.
Otherwise, it uses one cached CI image from the exact same repository. The local
CI cache must be trusted. The probe image must provide `df` and support a
read-only mount of the daemon's data directory.
The probe has no network access, pulls no image and runs with a read-only
filesystem and dropped capabilities. It uses an immutable local image ID.
If no eligible image exists, the directory or mount is unavailable, or the probe
fails or returns an invalid measurement, cleanup runs.
The requested image is still pulled after every cleanup decision.

Test selection, test-container arguments, timeouts and coverage collection are unchanged.
The disk check applies to CPU and GPU jobs that use this action. Runner dispatch
and test execution still contribute to end-to-end CI time.

Run the action's shell-command regression tests without Docker or GPUs:

```bash
python .github/tests/test_test_template_action.py -v
```
