import os
import time
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, LLM
from crewai_tools import MCPServerAdapter

load_dotenv()

llm = LLM(
    model=os.getenv("MODEL_NAME", "openai/agent-qwen7b-6gb"),
    base_url=os.getenv("OPENAI_API_BASE"),
    api_key=os.getenv("OPENAI_API_KEY", "ollama"),
    temperature=0.2,
    timeout=120,
    context_window_size=8192,
)

server_params = {
    "url": os.getenv("PI_MCP_URL", "http://localhost:8000/mcp"),
    "transport": "streamable-http",
}

def run_stress_test(turns: int = 10) -> None:
    durations: list[float] = []
    with MCPServerAdapter(server_params) as mcp_tools:
        agent = Agent(
            role="Multi-Node Stress Tester",
            goal="Execute sequential multi-node tool calls reliably and record telemetry notes.",
            backstory="You run controlled stability checks across MacBook, Windows GPU, and Pi 500.",
            tools=mcp_tools,
            llm=llm,
            verbose=False,
        )

        for turn in range(1, turns + 1):
            t0 = time.perf_counter()
            if turn < turns:
                desc = (
                    f"Turn {turn} of {turns}: Call save_lab_note with topic='day5-stress' and "
                    f"content='Turn {turn}/{turns} completed cleanly'. Reply with a 1-sentence confirmation."
                )
            else:
                desc = (
                    f"Turn {turn} of {turns}: Call save_lab_note with topic='day5-stress' and "
                    f"content='Turn {turn}/{turns} completed cleanly', then call query_lab_notes with "
                    f"topic='day5-stress' and limit=5. Summarize the retrieved records in 2-3 sentences."
                )

            task = Task(
                description=desc,
                expected_output="Concise execution summary with tool call confirmation.",
                agent=agent,
            )
            crew = Crew(agents=[agent], tasks=[task], verbose=False)
            output = crew.kickoff()
            elapsed = time.perf_counter() - t0
            durations.append(elapsed)
            print(f"[Turn {turn:02d}/{turns}] {elapsed:.2f}s -> {str(output).strip()[:120]}")

    avg_s = sum(durations) / len(durations)
    max_s = max(durations)
    print(f"\nCompleted {turns} turns | Avg: {avg_s:.2f}s | Max: {max_s:.2f}s | Total: {sum(durations):.2f}s")

if __name__ == "__main__":
    run_stress_test(turns=10)
