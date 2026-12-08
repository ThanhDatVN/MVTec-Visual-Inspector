# Project maintenance and archival rules

Read `PROJECT_STATE.md` and `TASK_TRACKER.md` before resuming the archival task.

- Preserve numerical workers, frozen contracts and source-byte bindings. Add adapters or documentation; do not rewrite historical experiments to make a failed method appear successful.
- Use repository-relative paths for new utilities. Historical provenance may contain absolute paths; preserve those records and explain their historical role.
- Keep public reader documentation in English. Keep the owner's Vietnamese learning curriculum in the private owner-profile archive outside Git and OneDrive, never in a public commit.
- Never print credentials, environment values or signed download URLs. `.env` is not a backup artifact and must not be included in bundles or publication payloads.
- No dataset pixels, raw anomaly maps, private predictions or vendor weights in Git history. Existing metric-only figures are allowed by the license guard.
- Preserve the existing MIT source license; dataset/model licenses are separate. Do not change repository visibility.
- The current master task requires a concrete publication plan for owner review before expanding publication. An exact cleanup plan and explicit approval are required before any deletion. Dry-run inventory is not approval.
- Do not start paid cloud computation or services for the archival task. Read-only local analysis, local tests and retrieval of already-published source are allowed.
- Do not follow filesystem junctions outside the workspace. Account for OneDrive synchronization before proposing deletion. Shared caches and other projects are out of scope.
- Only mark an artifact remotely verified after independently retrieving it and checking the intended SHA/revision. Keep unverified unique assets local.
- Document actual test and restore results. Keep `UNVERIFIED`, `NOT_RUN`, and proposed future work distinct from completed work.

These rules do not add a separate approval gate for routine, reversible local edits already authorized by the user.
