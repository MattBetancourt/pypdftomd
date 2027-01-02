## Why

Fixes #<!-- issue number, or n/a -->

<!-- Brief problem statement and context. Never attach credentials, sensitive
documents, or third-party PDFs. -->

## What changed

<!-- Focused summary of the change; call out any user-visible CLI, flag, API,
or skill behavior changes. When helpful (skip for trivial editorial edits),
lead with the smallest structural visual that makes the change clear (put
concrete before/after command or Markdown output in `Before / After` below
rather than repeating it here):
- Docs, skill, or file-layout change: shallow file tree or `diff`
- Packaging, CI, or multi-step workflow: Mermaid diagram
- Maintainer runtime/flow port: call tree or pseudocode `diff` -->

## Scope

<!-- External PRs are limited to docs, the agent skill, and packaging/CI;
runtime changes start in issues (see CONTRIBUTING.md). -->

- [ ] Docs or agent skill (`README.md`, `docs/`, `skills/pypdftomd/`)
- [ ] Packaging or CI (`pyproject.toml`, workflows, release tooling)
- [ ] Maintainer release / runtime (`src/pypdftomd/`)

## Before / After

<!-- Remove for purely editorial docs PRs. Show concrete before/after CLI,
Markdown, skill, or test output using synthetic or public-safe examples only. -->

- **Before:**
- **After:**

## Risk & blast radius

<!-- Remove for trivial editorial PRs.
Reversibility: two-way (cheap to revert) or one-way (hard to reverse, e.g.
public CLI/API contract or published release artifact).
Blast radius: e.g. docs/skill, packaging/CI, CLI/API/output — plus any likely
regressions to watch for. -->

- **Reversibility:** <!-- two-way | one-way -->
- **Blast radius:** <!-- one-line scope + potential ramifications -->

## Verification

- Checks run: _paste commands/checks and observed results_

> Security: report privately via [SECURITY.md](https://github.com/MattBetancourt/pypdftomd/blob/main/SECURITY.md), not a public PR.
