# Contributing

1. Create a virtual environment and install in editable mode: `pip install -e ".[tests]"`.
2. Run the tests: `pytest -q`. The tiny-LLM test runs only when `.[llm]` is installed.
3. Keep CST's vocabulary (codelet, memory object, mind, idea, workspace) for new entities, and
   put a new entity in the package CST would put it in (see `docs/cst_mapping.md`).
4. Never put passwords or keys in code, notebooks or tests. The Neo4j backend reads
   `NEO4J_PASSWORD` from the environment.
