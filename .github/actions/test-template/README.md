# Test template

The test template keeps Docker's cached images when its data filesystem has at
least 100 GiB free. This threshold is a cleanup policy, not a disk reservation or a capacity guarantee.
If free space is lower, or the filesystem cannot be inspected, cleanup keeps the
24-hour age filter and the current pull request's image-label exclusion. Cleanup
stays best effort; image-pull failures still fail the job.

Test selection, container arguments, timeouts and coverage collection are unchanged.
The disk check applies to CPU and GPU jobs that use this action. Runner dispatch
and test execution still contribute to end-to-end CI time.

Run the action's shell-command regression tests without Docker or GPUs:

```bash
python .github/tests/test_test_template_action.py -v
```
