"""interrupt() の最小サンプル: 途中で人間の入力を待つ。"""

from typing import TypedDict

import litellm
from langchain_litellm import ChatLiteLLM
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

litellm.modify_params = True

llm = ChatLiteLLM(model="anthropic/claude-sonnet-4-6")


class State(TypedDict):
    destination: str
    style: str
    plan: str


def ask_style_node(state: State) -> dict:
    """ユーザーに「どのスタイルで旅行するか」を聞く。"""
    style = interrupt(
        {
            "question": f"行き先『{state['destination']}』の旅行プランを立てます。どのスタイルにしますか？",
            "options": ["観光重視", "グルメ重視", "温泉重視"],
        }
    )
    return {"style": style}


def plan_node(state: State) -> dict:
    response = llm.invoke(
        [
            {
                "role": "user",
                "content": f"行き先『{state['destination']}』の{state['style']}の1日旅行プランを200字で書いて",
            }
        ]
    )
    return {"plan": str(response.content)}


graph = StateGraph(State)
graph.add_node("ask_style", ask_style_node)
graph.add_node("plan", plan_node)
graph.add_edge(START, "ask_style")
graph.add_edge("ask_style", "plan")
graph.add_edge("plan", END)
app = graph.compile(checkpointer=InMemorySaver())

config = {"configurable": {"thread_id": "demo-1"}}

# 行き先をユーザーから受け取る
destination = input("行き先を入力してください（例: 京都）: ").strip() or "京都"

# 初回実行: interrupt で停止する
result = app.invoke(
    {"destination": destination, "style": "", "plan": ""}, config
)
interrupt_data = result["__interrupt__"][0].value
print("\n中断: 人間に判断を仰ぎます")
print(f"  質問: {interrupt_data['question']}")
print(f"  選択肢: {interrupt_data['options']}")

# 人間がオプションから選ぶ
options = interrupt_data["options"]
style = ""
while style not in options:
    style = input(f"どれにしますか？ {options}: ").strip()

# Command(resume=...) で再開
result = app.invoke(Command(resume=style), config)
print("\n=== 完成プラン ===")
print(result["plan"])
