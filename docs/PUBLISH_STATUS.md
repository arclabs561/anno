# Publish status

## Current packages

The three crates.io packages share one release version. `anno-py` is a separate PyPI wheel and has `publish = false` for
crates.io.

| Crate | Package name | Publish | Notes |
|-------|-------------|---------|-------|
| `crates/anno` | `anno` | yes | Main library; owns the public extraction API. |
| `crates/anno-eval` | `anno-eval` | yes | Evaluation harnesses and datasets; depends on `anno`. |
| `crates/anno-cli` | `anno-cli` | yes | Command-line interface; depends on `anno` and `anno-eval`. |

The publish order is `anno` → `anno-eval` → `anno-cli`; the version constraints
between these packages must be updated together for a release.

## Publish command

The publish workflow (`.github/workflows/publish.yml`) fires on `v*` tag push and on workflow_dispatch from `main` with `confirm=publish`. Authentication uses crates.io trusted publishing (OIDC), no API tokens.

```bash
# Dispatch after pushing the release commit and verifying its CI:
gh workflow run publish.yml --ref main -f confirm=publish
```

Verify all three registry versions before creating and pushing the release tag
at the published commit. Check for existing local and remote tags first; never
reuse a tag from unrelated history. Push only the intended tag. The tag event
reruns the idempotent publish workflow.

A read-only job checks that the three package versions agree and that any release
tag matches that exact version before authentication. The publish job packages
each crate from the locked checkout in dependency order. It confirms the SHA-256
of the candidate archive against the crates.io index before advancing. A retry
can reuse an existing, unyanked version with identical bytes. A mismatch stops
the release and identifies the crate to investigate.

## Verify a published release

From a checkout with the Anno repository as `origin`, run the read-only audit
after tagging or when locating the sources for an older registry version.

```sh
python3 .github/scripts/rust_release.py audit-tag 0.15.0
```

The audit checks each archive against its unyanked sparse-index entry, reads the
embedded Git revision, and compares the three revisions with the remote tag.
A missing or different tag produces a failing exit status and identifies the
common published revision.

On November 30, 2026, all three 0.15.0 archives identified
`8395db97f26d47bbe2cb9fe33473ddeaac699605`. The manual publish run succeeded
on that commit. The remote had no `v0.15.0` tag when checked. Use the published
commit to reproduce this release. Its historical tag-triggered workflow predates
the checksum gate described above. [Publish run](https://github.com/arclabs561/anno/actions/runs/45138377042) · [Source](https://github.com/arclabs561/anno/commit/8395db97f26d47bbe2cb9fe33473ddeaac699605)

## Trusted-publisher configuration (crates.io)

Each published crate needs a trusted publisher entry on crates.io with:

- Repository: `arclabs561/anno`
- Workflow: `publish.yml`
- Environment: `crates-io`

If `cargo publish` returns `403 Forbidden: provided access token is not valid for crate <name>`, the entry for that crate is missing or has a mismatched workflow/environment. Fix on https://crates.io/crates/<name>/settings.
