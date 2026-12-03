"""Print the agent graph as ASCII (and Mermaid). Needs no API key.

Usage:  python -m scripts.show_graph
"""

from app.agent.graph import AgentDeps, build_graph
from tests.conftest import FakeEmbeddings, FakeLLM
from app.vectorstore import InMemoryStore

graph = build_graph(AgentDeps(store=InMemoryStore(), embeddings=FakeEmbeddings(), llm=FakeLLM()))
print(graph.get_graph().draw_ascii())
print()
print(graph.get_graph().draw_mermaid())
