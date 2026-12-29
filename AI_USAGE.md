# AI Usage Disclosure

## Tools

| Tool | Version / model | Period |
|---|---|---|
| Claude Code (Anthropic) — desktop app | Claude Opus 5.5 | December 2026 |

## What the AI did

The AI was used as a programming assistant with permission to read/write files and run commands on
the team's machine. Its involvement:

| Item | AI involvement | Files |
|---|---|---|
| Environment setup (MS-MPI, CUDA Toolkit, VS Build Tools via winget) | Ran the install commands, proposed by the AI and approved by the team | — |
| PCAM design, choice of variants to compare | Proposed by the AI from the Topic 1 assignment | `src/` (design notes were in the file header comments up to commit `6037e1b`) |
| Sequential, OpenMP, MPI and CUDA source code | First version written by the AI | `include/`, `src/` |
| Deterministic data generator, CSV format | Written by the AI | `include/common.h` |
| Build, test, experiment, analysis and plotting scripts | Written by the AI | `scripts/`, `tests/` |
| Running the experiments, collecting data | The AI ran the scripts on the team's machine | `results/` |
| README, report draft | Drafted by the AI | `README.md`, `docs/` |
| Git history | Commits were made by the AI under the team's account; each one carries a `Co-Authored-By: Claude` trailer | — |

## What the team verified

> **To be filled in honestly by the team** — e.g. read and can explain every function, re-ran
> `tests/run_tests.sh` and `run_experiments.sh` themselves, what was changed or rewritten by hand,
> how the results were checked against theory (Amdahl's law, memory bandwidth, ...).

- [ ] ...
- [ ] ...

## Built-in automatic checks

* `tests/run_tests.sh`: every version/variant must converge with `‖x − x*‖∞ < 1e-6` (the exact
  solution `x*` is known); the dot product must have relative error < 1e-10 vs. a Kahan sum; parallel
  Jacobi must take **exactly the same number of iterations** as the sequential version (Jacobi is
  deterministic).

## Limitations

* AI output can be wrong. Every number in the report comes from `results/raw/*.csv` measured by the
  programs, not from AI estimates.
