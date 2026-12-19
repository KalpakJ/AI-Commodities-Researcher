# How this was built

A running log of what was delegated to Claude Code, what was rewritten by hand, and where the
agent was wrong.

## Day 1 (Sat 20 Dec 2026): repo foundation

**Delegated to Claude Code**
- uv project (Python 3.12, src layout), ruff, mypy (strict), pytest config in `pyproject.toml`
- Package skeleton under `src/gasdesk/` matching the layout in `CLAUDE.md`
- `Settings` class for env-var config, with smoke tests
- GitHub Actions CI: lint, format check, mypy, pytest, and a job that boots Docker Compose and
  checks the pgvector extension is installed
- Docker Compose with Postgres 17 + pgvector

**Rewritten by hand**
- (fill in)

**Where the agent was wrong**
- (fill in)
