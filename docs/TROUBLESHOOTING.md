# Troubleshooting

**Wrong source after cloning.** The default branch is historically behind the current research branch. Use the pinned verified revision in the restore lock, not an assumed default HEAD. Check `git rev-parse HEAD` before testing artifacts or metrics.

**Windows Torch/DLL import failure.** Use a supported Python version and rebuild an isolated environment from trusted wheels. Do not disable Smart App Control, antivirus or certificate validation. Core CPU tests do not require importing Torch; install model extras only when needed. Historical CUDA package records are not a portable lock for every machine.

**Dataset not found or wrong category layout.** Run `inspector audit` with an explicit `--data-root`. Check the configured adapter and original split names. The CLI resolves an explicit argument before a configured root; an environment variable does not override every existing config value. Do not hardcode another laptop's absolute path.

**Unexpected threshold behavior.** Inspect the source split, comparator, calibration count and effective rate. A small normal sample cannot guarantee an arbitrary1% operating point. Keep oracle/test-label-derived thresholds explicitly labeled as oracle analyses.

**A new worker cannot resume an old directory.** Verify payload/source identities. Use a new execution revision or an explicitly tested recovery adapter and keep the previous failure receipt. Do not remove an existing-start marker to bypass a guard.

**Public gain disappears in the full system.** Replay the exact incumbent, match backend/capacity/normal roles and test actual fusion utility. Passing numerical gates or beating a weak component control is insufficient.

**Benchmark remains UPLOADING.** The17.12GB archive can take hours on a slow upstream link. Check actual upload progress and the existing submission's RESUME control; do not confuse transport time with inference or server evaluation. Avoid creating duplicate submissions unnecessarily. Once evaluation is complete, read the scored row and preserve the same file/hash association.

**Backup upload succeeds but restoration is unknown.** Keep the local original. Retrieve the exact revision independently, verify the complete SHA and test the appropriate restore level. Do not replace unknowns with guessed URLs, zeros, fabricated model availability or a broad deletion command.
