import os
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, LLM
from crewai_tools import MCPServerAdapter

load_dotenv()

llm = LLM(
    model=os.getenv("MODEL_NAME", "openai/agent-qwen7b-6gb"),
    base_url=os.getenv("OPENAI_API_BASE"),
    api_key=os.getenv("OPENAI_API_KEY", "ollama"),
    temperature=0.2,
)

server_params = {
    "url": os.getenv("PI_MCP_URL", "http://localhost:8000/mcp"),
    "transport": "streamable-http",
}

with MCPServerAdapter(server_params) as mcp_tools:
    print("Discovered Pi 500 tools:", [t.name for t in mcp_tools])

    lab_agent = Agent(
        role="Multi-Node Lab Coordinator",
        goal="Record and verify lab state using remote MCP tools on the Raspberry Pi 500.",
        backstory="You coordinate tasks between the MacBook orchestrator, Windows GPU node, and Pi 500 tool server.",
        tools=mcp_tools,
        llm=llm,
        verbose=True,
    )

    verify_task = Task(
        description=(
            "First call save_lab_note with topic='mesh-check' and content='MacBook -> Windows GPU -> Pi 500 verified'. "
            "Second, call query_lab_notes with topic='mesh-check             the retrieved note details."
        ),
        expected_output="Confirmation that the note was persisted to SQLite on the Pi 500 and retrieved.",
        agent=lab_agent,
    )

    crew = Crew(agents=[lab_agent], tasks=[verify_task], verbose=True)
    result = crew.kickoff()
    print("\n=== Final Result ===\n", result)
