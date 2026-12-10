# Security and responsible handling

Do not put a token, password, private key, signed URL or an account configuration into an issue, notebook output, result JSON, commit message or chat transcript. `.env.example` contains placeholders; the real `.env` remains local and excluded from Git. Credential-manager entries and shared user caches are outside a project cleanup.

If a credential appears in Git history, removing the working file is insufficient. Notify the owner through an existing private channel, revoke/rotate the credential and agree on history remediation. Use GitHub private vulnerability reporting if enabled. Otherwise contact the repository owner privately; do not publish the secret in an issue. No unverified contact address is supplied here.

`scripts/audit_project_security.py` scans all reachable Git blobs and tracked working files without displaying matches. It also flags notebook outputs or embedded image MIME records in historical notebooks. The existing publication audit additionally checks frozen source/metadata bindings. A zero-finding pattern scan is useful evidence, not proof that every possible secret or personal-data format has been detected.

Treat downloaded archives, model files and configuration as untrusted inputs. Verify SHA/revision and licensing before use. Restore only expected relative paths; reject absolute archive members, parent traversal and links escaping the target. Do not automatically execute a downloaded training script, enable remote model code, install a service, or start GPU jobs during restoration.

The [existing source license](LICENSE) does not grant rights to datasets or vendor backbones. Keep those assets private while their applicable terms and owner access are reviewed. Dataset imagery is excluded from repository history. Keep the personal Vietnamese curriculum outside Git and the synced workspace.

No archival tool in this task grants deletion permission. An exact path/size/hash/restore plan and explicit owner approval are required before cleanup. A dry run, duplicate checksum, successful upload or storage quota is not that approval.
