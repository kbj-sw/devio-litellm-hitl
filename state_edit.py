"""interrupt 中にステートを編集する: タイムトラベルとも組み合わせる。

ユーザーが LLM の出力を直接編集してから次のノードに進む例。
"""

from typing import TypedDict

import litellm
from langchain_litellm import ChatLiteLLM
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

litellm.modify_params = True

llm = ChatLiteLLM(model="anthropic/claude-sonnet-4-6")


class State(TypedDict):
    request: str
    draft: str
    final: str


def draft_node(state: State) -> dict:
    response = llm.invoke([{"role": "user", "content": f"次の依頼に150字で答えて: {state['request']}"}])
    return {"draft": str(response.content)}


def review_node(state: State) -> dict:
    """人間にドラフトを見せ、編集または承認させる。"""
    edited = interrupt(
        {
            "type": "review",
            "draft": state["draft"],
            "instruction": "編集後のテキストを返すか、空文字なら承認とみなします。",
        }
    )
    if edited.strip():
        return {"final": edited}
    return {"final": state["draft"]}


graph = StateGraph(State)
graph.add_node("draft", draft_node)
graph.add_node("review", review_node)
graph.add_edge(START, "draft")
graph.add_edge("draft", "review")
graph.add_edge("review", END)
app = graph.compile(checkpointer=InMemorySaver())

config = {"configurable": {"thread_id": "edit-1"}}

# 初回実行
result = app.invoke(
    {"request": "AIエージェントとは何かを説明する1文", "draft": "", "final": ""},
    config,
)
draft = result["__interrupt__"][0].value["draft"]
print(f"AIのドラフト: {draft}")

# 人間が編集して resume
edited_text = "AIエージェントとは、LLMを核に自律的に思考し、ツールを使って目的を達成するシステムです。"
result = app.invoke(Command(resume=edited_text), config)
print(f"\n=== 最終出力 ===\n{result['final']}")
