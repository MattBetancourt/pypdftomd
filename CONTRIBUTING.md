# Contributing

Bug reports, feature requests, and pull requests for documentation, the agent
skill, and packaging are welcome. Search existing issues before opening a new
one. For a bug, use the
[bug report form](https://github.com/MattBetancourt/pypdftomd/issues/new/choose)
and include a small, shareable reproducer when possible. Do not upload sensitive
documents, credentials, or third-party PDFs. A synthetic PDF that demonstrates
the problem is useful.

For suspected security vulnerabilities, follow the private reporting process in
[SECURITY.md](SECURITY.md) instead of opening a public issue.

## Pull request scope

`pypdftomd` maintains its runtime codebase and full synthetic regression suite
in an upstream private repository. External pull requests here are restricted
to **documentation, `skills/pypdftomd/SKILL.md`, and packaging/CI**. Runtime
extraction, CLI, API, and OCR changes arrive through GitHub issues so fixes can
be validated against the private test suite and benchmark corpus before porting.

To propose an in-scope change, open a pull request describing the problem, the
change, and how you checked it. `pypdftomd` requires Python 3.12 or newer; see
the [README](README.md) for installation and usage. Contributions are subject
to the project's [license](LICENSE). The agent skill files under
[skills/pypdftomd/](skills/pypdftomd/SKILL.md) are separately licensed under
the [MIT License](skills/pypdftomd/LICENSE).
