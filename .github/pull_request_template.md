## Why

Fixes #<!-- issue number, or n/a -->

<!-- Problem in a few sentences. For a bug, include a synthetic PDF or steps
to generate one, with expected vs actual output. Never attach credentials,
sensitive documents, or third-party PDFs. -->

## What changed

<!-- The focused change and why. Call out user-visible CLI, flag, or API changes. -->

## Scope

- [ ] Runtime: extraction, CLI, API, OCR (`src/pypdftomd`)
- [ ] Packaging: build, dependencies, CI, release (`pyproject.toml`, workflows)
- [ ] Docs: `README.md`, `CHANGELOG.md`, `SECURITY.md`, `skills/`, templates

## Verification

<!-- State what you ran; CI only smoke-tests the installed wheel. n/a is fine for docs-only. -->

- [ ] Commands / manual checks: _paste commands and results_
- [ ] Bug fix has a reproducer: synthetic PDF or exact command, with expected vs actual
- [ ] Runtime, CLI, API, or packaging change: installed-wheel smoke (`scripts/smoke_installed.py`; CI also covers Ubuntu, Windows, Python 3.12)
- [ ] Dependency bump: smoke cited at a commit, and `THIRD_PARTY_NOTICES.md` updated
- [ ] `CHANGELOG.md` updated under Unreleased, or n/a

## Benchmarks

<!-- Only when README scores, peer pins, or methodology prose change. -->

- [ ] Not touched: scores, peer versions, and methodology prose unchanged
- [ ] Reproducible: benchmark repro-repo commit `commit-sha`, with peer pins, PDF set, and run config stated; before → after and date in the body
- [ ] Partial/pairwise runs kept out of the ranked table

> Security: report privately via [SECURITY.md](SECURITY.md), not a public PR.
