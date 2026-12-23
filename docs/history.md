# Historical commit identifiers

[Research documents](README.md) · [Experiment register](../reports/README.md)

Commit attribution metadata was normalized on 2026-12-23. This changed commit identifiers
throughout the affected history. All 346 commits reachable from the published branches and
release tag were checked: file trees, author/committer identities, timestamps, commit order
and parent relationships were preserved. Only the selected attribution trailers were removed
from 93 messages. The subsequent documentation and compatibility fixes are separate changes.

Historical run records, implementation identifiers, configuration hashes, submission archive
digests and recorded experiment results retain their original values. In particular,
`git_sha` in an old `result.json` describes the commit identifier at the time of that run.

Use [history-map.csv](history-map.csv) to translate an original full commit identifier into
the corresponding commit in the normalized history. Search the first column for an old full
SHA or its unique prefix, then use the second column with `git show` or GitHub's commit view.
The mapping covers `main`, `research/modal-improvements-20261202` and commits reachable from
the `v1.0` tag at the time of normalization.

Do not replace historical provenance fields with new identifiers: those fields are part of
the experiment record. New runs record their current source identity as usual.
