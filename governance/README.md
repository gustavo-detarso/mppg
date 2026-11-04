# MPPG Governance

This directory is the versionable normative layer for Software MPPG / Academic Pipeline governance.

## Primary authority

`MPPG_PROMPT_MASTER_CANONICO.md`

SHA-256 of the current authority (v4; v3 was the historical bootstrap):

`88f90af60b231300a68e1d4efa2f35bf961cf7b094c00382a6af612472d6bd4d`

The Prompt Master is the first normative authority for every front.

## Directory map

- `MPPG_PROMPT_MASTER_CANONICO.md` — normative authority.
- `policy/MPPG_POLICY_COMPILED.json` — machine-readable derivative; never overrides the Master.
- `schemas/` — schemas for the future orchestrator's ledgers, approvals and AI adjudications.
- `contracts/` — operational architecture and gate contracts.
- `templates/` — initial state templates.
- `MANIFEST.sha256` — byte-level integrity of this governance package, including `bplus/`.
- `bplus/` — researcher-defined pillars, scientific approval contract, multi-search design and provenance.
- `../dissertacao/01_projeto/protocolo_revisao/` — scientific protocol (separate scientific authority, not silently amended).

## External operational state

The bootstrap also prepares, without putting them in Git:

- `~/.local/state/mppg-orchestrator/current/`
- `~/.local/state/mppg-orchestrator/evidence/`
- `~/.local/state/mppg-orchestrator/logs/`
- `~/.local/share/mppg-orchestrator/`

## API key

The future orchestrator must read `OPENAI_API_KEY` only from the environment.

No governance artifact may contain the API token.

## Git governance

Materializing this directory does not authorize staging, commit or publication. Those remain separate gates.

## Acceptance guard

`validators/acceptance_guard.py` is a deterministic policy guard for the future
orchestrator. It validates `FRONT_CLASS`, derives product/user acceptance
requirements fail-closed, blocks staging while required user acceptance is
pending, and computes closure from gate state rather than hardcoded success.

See `contracts/USER_ACCEPTANCE_DERIVATION.md`.

## Permanent AI orchestrator

Routine command after closure: `mppg-orchestrator run`.
