# Agent platform (vendored snapshot)

Read-only copy of the multi-domain agent platform (shared `agent_core` plus the `msm`, `fivem1e`,
`abnormal`, `mms` and `demo` domains). It is a snapshot, not a live link: Work imports the MMS read tools and Views client directly.
It does not start a second MMS agent. The other domains are not registered in Work.

| Item | Value |
|---|---|
| Upstream repository | `mkac-ai/ai-common/msm-agent` (internal GitLab, branch `main`) |
| Source commit | `790bffd60f35856533204bf41e5e4dd95a8f1441` (2026-12-11) |
| Imported on | 2026-12-15 |
| Method | `git archive 790bffd agent knowledge` from the committed tree (working-tree edits excluded) |
| Tree `agent/` | `abd128a49c32e9037e9b802cc523810d10a82865` |
| Tree `knowledge/` | `fb9f5e8346c4ba55ece063cfddb81d553e776c5f` |

Included: `agent/`, `knowledge/`. Left out on purpose: `docs/`, `specs/`, `reference/` (source dumps),
the upstream `CLAUDE.md` / `AGENTS.md`, and every runtime file (`.env`, `.venv`, `data/`, `logs/`).
`.gitignore` in this folder re-includes the upstream test fixture under `agent/tests/msm/data/`.
`.gitattributes` exempts imported `agent/` files from trailing/EOF whitespace checks, preserving
upstream bytes rather than reformatting the snapshot.

## Verify the copy

After committing, `git rev-parse HEAD:agents/agent-platform/agent` must equal the `agent/` tree hash
above, and the same for `knowledge/`. A difference means the copy was edited.

## Update

1. In the upstream checkout run `git archive <new-commit> agent knowledge` into an empty directory.
2. Diff it against this folder, review, then replace the files.
3. Update the commit and tree hashes above and commit on its own.

## Do not edit here

Fix the upstream repository and re-import. Local edits make the next import produce conflicts.
Module tests must run on the server that hosts the upstream checkout (see `agent/README.md`);
this machine's `scripts/meibook-python` environment does not carry the platform's dependencies.

## Import verification (2026-12-15)

- 671 upstream files, no symlinks; local `agent/` and `knowledge/` are byte-identical to the archive.
- No runtime state or nested Git repository was imported. No Production service was changed.
- Module tests on the server: **not run**. The local Meibook safety hook rejected remote Python
  execution; the import does not bypass that restriction. Run the offline per-domain suites on
  the server before enabling or modifying the vendored agents. No live eval was run.
- Meibook full harness before commit: 1224 backend tests passed, 2 existing Compose routing tests
  failed (`test_compose_ollama_routing.py`: host bridge address and `ollama-proxy` expectations).
  Frontend, static checks, JSON and Dev Compose syntax passed. Imported upstream whitespace is
  handled by the scoped attribute above; the full harness is not claimed green.
