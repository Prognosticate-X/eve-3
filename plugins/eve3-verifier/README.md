# EVE-3 Verifier Plugin

Universal plugin bundle exposing EVE-3's 5 core neurosymbolic tools:

- `eve3_verify` — hard-isolated subprocess sandbox verification (`python_pure` & `dsl`)
- `eve3_distinguish` — Bayesian Information Gain distinguishing probe synthesis
- `eve3_synthesize` — CEGIS + Bottom-Up OE rule synthesis (`dsl`)
- `eve3_crystallize` — AST Anti-Unification & verified pattern persistence (SQLite WAL)
- `eve3_recall` — reusable operator/pattern retrieval

## Install

```bash
pip install -e ".[agent]"
```

### Antigravity
Copy `plugins/eve3-verifier/` to `~/.gemini/config/plugins/eve3-verifier/` and enable it under **Customizations / Plugins**.

### Cursor / Claude Code / Any MCP Client
Add the server entry from `mcp_config.json` (or run `eve3-mcp --transport stdio`) to your client's MCP configuration file.

### Direct Python Agent SDK
```python
from eve3 import EveToolkit

toolkit = EveToolkit(db_path=".eve3/library.db")
openai_tools = toolkit.to_openai_tools()
result = toolkit.dispatch("eve3_distinguish", {
    "candidates": ["def f(xs): return xs[0] if xs else 0", "def f(xs): return max(xs) if xs else 0"],
    "examples": [{"input": [1, 1], "output": 1}],
})
```

