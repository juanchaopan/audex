# ADR 0007: Incremental Versioned Local Configuration and State Migrations

## Context

Audex stores persistent user configuration and local application state under `%APPDATA%\Audex\` across application upgrades on users' Windows machines. As features such as model profiles, audio device preferences, and overlay customization evolve, upgrading from older releases (including skipping intermediate versions) must remain safe and deterministic.

## Options Compared

1. **No migration runner (backward-compatible config defaults only)**: Simplest upfront, but ad-hoc fallback code accumulates across versions and cannot cleanly transform renamed/restructured files.
2. **Project-owned sequential versioned migration runner in `audex-core`**: Applies versioned migrations (`V1`, `V2`, ...) in ascending order at startup, records applied versions and checksums, refuses tampered historical migrations, and supports migrating to any target version for automated migration tests.

## Decision

Implement a **sequential versioned Rust migration runner in `audex-core/src/migrations/`** for `%APPDATA%\Audex\` files, starting with `V1` creating the initial `config.toml` and state metadata. Keep `%LOCALAPPDATA%\Audex\models\` as rebuildable cache data and user transcripts in the configured output folder as unmigrated plain-text files.

## Reasons

- Guarantees clean upgrades even when users jump across multiple released versions.
- Prevents silent corruption if a merged migration script is accidentally altered later.
- Enables dedicated automated migration tests verifying `previous -> new` upgrades on throwaway directories before release.

## Costs

- Adds initial scaffolding and migration-test maintenance for every schema change.

## When to Revisit

- If Audex introduces an embedded local database (such as SQLite for searchable transcript history), return to Architect Step 7 to select a dedicated database migration tool (e.g., `refinery` or `sqlx-cli`) alongside or replacing file migrations.

Last changed: #1 (2026-12-13)
