import os
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, LLM
from crewai_tools import MCPServerAdapter

load_dotenv()

llm = LLM(
    model=os.getenv("MODEL_NAME", "openai/agent-qwen7b-6gb"),
    base_url=os.getenv("OPENAI_API_BASE"),
    api_key=os.getenv("OPENAI_API_KEY", "ollama"),
    temperature=0.1,
    timeout=120,
    context_window_size=8192,
)

telemetry_params = {
    "url": os.getenv("PI_TELEMETRY_URL", "http://localhost:8001/mcp"),
    "transport": "streamable-http",
}

with MCPServerAdapter(telemetry_params) as telemetry_tools:
    print("Telemetry tools:", [t.name for t in telemetry_tools])

    inspector = Agent(
        role="Cluster Telemetry Inspector",
        goal="Inspect Pi 500 health, service status, SQLite stats, and Windows Ollama GPU residency without mutating state.",
        backstory="You report accurate read-only infrastructure telemetry across the homelab.",
        tools=telemetry_tools,
        llm=llm,
        verbose=True,
    )

    health_task = Task(
        description=(
            "Call get_pi_health, get_service_status for 'mcp-core.service', get_sqlite_stats, and get_windows_ollama_status. "
            "Return a concise health summary including Pi temperature in C, service state, total SQLite notes, "
            "installed/loaded Windows Ollama models, and each loaded model's gpu_offload_pct and vram_gb."
        ),
        expected_output="A concise read-only cluster and GPU residency report.",
        agent=inspector,
    )

    crew = Crew(agents=[inspector], tasks=[health_task], verbose=True)
    print("\n=== Telemetry Summary ===\n", crew.kickoff())
