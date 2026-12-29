# Contributing

Please [create an issue](https://github.com/ComputationalPhysiology/cardiac-coordinates/issues/new) that
describes the bug or the missing feature before you open a pull request, so that we can discuss it.

## Development

Install the package with its test dependencies in an environment that has DOLFINx, and the
pre-commit hooks:

```
python3 -m pip install -e ".[test]" pre-commit
pre-commit install
```

Before you open a pull request, run what CI runs:

```
python3 -m pytest -q
mpirun -n 2 python3 -m pytest -q -m mpi
pre-commit run --all-files
```

The [README](README.md#tests) lists the remaining checks, such as the run without PETSc and the slow
reference comparison.

## Agent skill

`plugins/cardiac-coordinates/skills/ventricular-coordinates/` is an [agent skill](https://agentskills.io) for users of the
package, published through `.claude-plugin/marketplace.json`. It names functions, arguments, command-line options,
defaults and markers of the package, so it goes stale when the code changes.

**When you add a feature or change behaviour, update the skill in the same pull request:**

- describe a new feature where a user would need it: a choice in `SKILL.md`, the details in the
  reference file it belongs to, and pitfalls in `gotchas.md`;
- remove a gotcha that you fixed, or say which version fixed it;
- update the version that `SKILL.md` says it describes;
- run `python3 -m pytest tests/test_agent_skill.py`. It checks that every function, argument and command-line option
  the skill names exists and that its first example runs. It cannot tell that a new feature is
  missing from the skill, so that part is up to you and the reviewer;
- keep tests of the skill in that file, where they all get the marker `agent_skill`. A build that does
  not ship `plugins/`, such as a conda build, can skip them with `python3 -m pytest -m "not agent_skill"`;
- when a change affects how the packages work together, check the "Related skills" section here and
  in the related repositories.

`plugin.json` has no version on purpose: installs follow the repository's commits, so a release
needs no change to it.
