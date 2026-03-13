import traceback

try:
    from langchain.agents import AgentExecutor, create_react_agent
    print("OK")
except Exception as e:
    with open("import_err.txt", "w", encoding="utf-8") as f:
        f.write(traceback.format_exc())
    print("Error saved to import_err.txt")
