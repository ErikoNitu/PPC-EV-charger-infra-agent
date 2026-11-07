<!-- code-review-graph MCP tools -->
## MCP Tools: code-review-graph

**This project has a knowledge graph. Start with the code-review-graph
MCP tools to narrow scope, then read the source.** The graph is cheaper than scanning files and
gives you structural context (callers, dependents, test coverage) that file search cannot.

### When to use graph tools FIRST

- **Exploring code**: `semantic_search_nodes_tool` or `query_graph_tool` instead of Grep
- **Understanding impact**: `get_impact_radius_tool` instead of manually tracing imports
- **Code review**: `detect_changes_tool` + `get_review_context_tool` instead of reading entire files
- **Finding relationships**: `query_graph_tool` with callers_of/callees_of/imports_of/tests_for
- **Architecture questions**: `get_architecture_overview_tool` + `list_communities_tool`

### Verify in the source

- Narrow scope with the graph, then read the source. Do not change code from graph output alone.
- For any non-trivial change, read the implementation and the relevant tests before concluding.
- Verify the exact source when touching behavior, database logic, migrations, retries, fallbacks,
  recovery, or compatibility code.
- When the graph and the source disagree, the source wins. The graph may be stale or may not
  model that relationship.
- An empty graph result can mean "not indexed" or "not statically visible", not "does not exist".

### Key Tools

| Tool | Use when |
| ------ | ---------- |
| `detect_changes_tool` | Reviewing code changes — gives risk-scored analysis |
| `get_review_context_tool` | Need source snippets for review — token-efficient |
| `get_impact_radius_tool` | Understanding blast radius of a change |
| `get_affected_flows_tool` | Finding which execution paths are impacted |
| `query_graph_tool` | Tracing callers, callees, imports, tests, dependencies |
| `semantic_search_nodes_tool` | Finding functions/classes by name or keyword |
| `get_architecture_overview_tool` | Understanding high-level codebase structure |
| `refactor_tool` | Planning renames, finding dead code |

### Workflow

1. The graph auto-updates on file changes (via hooks).
2. Use `detect_changes_tool` for code review.
3. Use `get_affected_flows_tool` to understand impact.
4. Use `query_graph_tool` pattern="tests_for" to check coverage.
<!-- /code-review-graph MCP tools -->

## GridSight worker rules (Linear workflow)

Source of truth for work is **Linear** (team Grid_sight_2026, key `GRI`). Plan: `GridSight_implementation_plan.md`; scope: `GridSight_revised.md`; backlog to import: `docs/linear_backlog.md`.

1. Take one ticket in state **Ready** matching your model label; move it to **In Progress** and assign yourself.
2. Worktree + branch from latest `main`, named with the Linear identifier: `<ws>/<GRI-123>-<slug>`.
3. Read `gridsight/contracts/README.md` and the ticket. Edit only the paths the ticket lists.
4. Small, frequent commits; commit messages reference the ticket (`GRI-123: ...`). No single giant commit.
5. Run `make check`, rebase on `main`, push, open a PR (template: change, ticket link, tests, metrics, limitations). Move ticket to **In Review**.
6. **Never merge.** Every PR needs a human approval; only a human merges (rebase-merge or merge commit, no squash). Reviewer agents may comment but their review does not count as the approval.
7. Forbidden: committing data/secrets/large binaries; editing `gridsight/contracts/` or `configs/` splits; reading the test split outside `models/evaluation`; tuning on test; force-push; merging any PR; inventing data sources/URLs.
8. Blocked: comment on the ticket, set **Blocked** (label `data-blocked` for data), stop. Don't work around a contract.
9. Ticket comments are the agent's log: post progress, PR link, and test results there.
