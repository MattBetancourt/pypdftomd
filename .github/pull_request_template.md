## Why

Fixes #<!-- issue number, or n/a -->

<!-- Brief problem statement and context. Never attach credentials, sensitive
documents, or third-party PDFs. -->

## What changed

<!-- Focused summary of the change. Call out any user-visible CLI, flag, API,
or skill behavior changes. -->

## Scope

<!-- External PRs are limited to docs, the agent skill, and packaging/CI;
runtime changes start in issues (see CONTRIBUTING.md). -->

- [ ] Docs or agent skill (`README.md`, `docs/`, `skills/pypdftomd/`)
- [ ] Packaging or CI (`pyproject.toml`, workflows, release tooling)
- [ ] Maintainer port / release (`src/pypdftomd/`)

## Verification

<!-- State what you ran locally (see .github/workflows/ci.yml for CI checks). -->

- [ ] Checks run: _paste commands/checks and results_
- [ ] Packaging / runtime change (if applicable): installed-wheel smoke and CI checks pass
- [ ] Agent skill change (if applicable): skill validation passes
- [ ] Dependencies changed (if applicable): `THIRD_PARTY_NOTICES.md` updated
- [ ] `CHANGELOG.md` updated (under `Unreleased` or the target release section), or n/a

## Benchmarks

<!-- Only required if benchmark scores, peer versions, or methodology prose changed. -->

- [ ] Unchanged (scores, peer versions, and methodology prose untouched)
- [ ] Updated: cited a verified benchmark repro commit (with pins, dataset, run config, date, and before -> after) and kept partial/pairwise runs out of the ranked table

> Security: report privately via [SECURITY.md](SECURITY.md), not a public PR.
