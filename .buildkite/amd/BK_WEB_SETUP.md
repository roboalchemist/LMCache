# Buildkite Web UI Setup: AMD Unit Tests

**Pipeline file**: `.buildkite/pipeline.yml`

**GitHub trigger settings**:
- Filter: `build.pull_request.labels includes "amd" || build.pull_request.labels includes "full" || build.branch == 'dev'`
- Rebuild on PR label change: Yes
- Skip queued / cancel running branch builds: Yes

This pipeline consumes scarce ROCm capacity, so it should be label/branch
gated instead of running on every PR.

### Trigger strategy

| Condition | Result |
|-----------|--------|
| PR label includes `amd` | run the AMD unit-test pipeline |
| PR label includes `full` | run the AMD unit-test pipeline |
| branch is `dev` | run the AMD unit-test pipeline |
| any other PR | do not run the AMD unit-test pipeline |

The repository pipeline contains a matching in-YAML safeguard for PR
admission on the `unit-tests-amd` pipeline slug, but the Buildkite UI filter
is still recommended so unlabeled PRs do not create empty builds.
