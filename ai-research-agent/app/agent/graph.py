"""LangGraph workflow definition."""
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from app.agent import nodes
from app.agent.state import ResearchState


def build_graph():
    g = StateGraph(ResearchState)
    g.add_node("ingest", nodes.ingest_node)
    g.add_node("plan", nodes.plan_node)
    g.add_node("research", nodes.research_node)
    g.add_node("analyze", nodes.analyze_node)
    g.add_node("write_report", nodes.report_node)
    g.add_node("critic", nodes.critic_node)
    g.add_node("refine", nodes.refine_node)
    g.add_node("no_sources", nodes.no_sources_node)

    g.add_edge(START, "ingest")
    g.add_edge("ingest", "plan")
    g.add_edge("plan", "research")
    g.add_conditional_edges(
        "research", nodes.route_after_research, {"analyze": "analyze", "no_sources": "no_sources"}
    )
    g.add_edge("analyze", "write_report")
    g.add_conditional_edges("write_report", nodes.route_after_report, {"critic": "critic", "end": END})
    g.add_conditional_edges("critic", nodes.route_after_critic, {"refine": "refine", "end": END})
    g.add_edge("refine", "research")  # the review loop
    g.add_edge("no_sources", END)
    # MemorySaver keeps per-thread task progress/state (thread_id = session id)
    return g.compile(checkpointer=MemorySaver())


research_graph = build_graph()
