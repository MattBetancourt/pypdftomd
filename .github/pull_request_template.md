## Why

Fixes #<!-- issue number, or n/a -->

<!-- Brief problem statement and context. Never attach credentials, sensitive
documents, or third-party PDFs. -->

## What changed

<!-- Focused summary of the change; call out any user-visible CLI, flag, API,
or skill behavior changes. When helpful (skip for trivial editorial edits),
lead with the smallest visual that makes the change clear:
- Logic/flow change: pseudocode, call tree, or `diff` sketch
- File/layout change: shallow file tree or `diff`
- Multi-step interaction: Mermaid diagram
- Output/CLI change: before/after Markdown or command output -->

## Before / After

<!-- Remove for purely editorial docs PRs. Show concrete before/after output,
behavior, or failing-to-passing check using synthetic or public-safe examples
only. -->

- **Before:**
- **After:**

## Scope

<!-- External PRs are limited to docs, the agent skill, and packaging/CI;
runtime changes start in issues (see CONTRIBUTING.md). -->

- [ ] Docs or agent skill (`README.md`, `docs/`, `skills/pypdftomd/`)
- [ ] Packaging or CI (`pyproject.toml`, workflows, release tooling)
- [ ] Maintainer release / runtime (`src/pypdftomd/`)

## Risk & blast radius

<!-- Remove for trivial editorial PRs. -->

- **Door:** <!-- two-way (easy to revert) | one-way (CLI/API/release impact) -->
- **Blast radius:** <!-- e.g. docs/skill, packaging/CI, CLI/API/output -->

## Verification

- Checks run: _paste commands/checks and observed results_

> Security: report privately via [SECURITY.md](https://github.com/MattBetancourt/pypdftomd/blob/main/SECURITY.md), not a public PR.
