"""ツール実行の前に人間の承認を求めるパターン。

危険なツール（送信、削除、決済など）を呼び出す前に interrupt して
人間に「許可するか／パラメータを修正するか／拒否するか」を選んでもらう。
"""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_litellm import ChatLiteLLM
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import Command, interrupt


@tool
def send_email(to: str, subject: str, body: str) -> str:
    """指定された宛先にメールを送信します（実運用では実際にAPIを呼ぶ）。"""
    return f"送信完了: {to} / {subject}"


@tool
def get_emails() -> str:
    """受信トレイのメールを取得します。"""
    return "新着メール: 鈴木さんから案件の確認依頼が1通"


tools = [send_email, get_emails]
tool_map = {t.name: t for t in tools}
llm = ChatLiteLLM(model="openai/gpt-5-mini").bind_tools(tools)

# 承認が必要な「危険なツール」のリスト
DANGEROUS_TOOLS = {"send_email"}


def agent_node(state: MessagesState) -> dict:
    sys = SystemMessage(content="メールアシスタントです。ツールを使って対応してください。")
    response = llm.invoke([sys, *state["messages"]])
    return {"messages": [response]}


def approval_node(state: MessagesState) -> dict:
    """危険なツール呼び出しがあれば承認を求める。"""
    last = state["messages"][-1]
    if not isinstance(last, AIMessage) or not last.tool_calls:
        return {}

    new_messages = []
    for call in last.tool_calls:
        if call["name"] in DANGEROUS_TOOLS:
            decision = interrupt(
                {
                    "type": "tool_approval",
                    "tool": call["name"],
                    "args": call["args"],
                    "options": ["approve", "edit", "reject"],
                }
            )
            if decision["action"] == "approve":
                result = tool_map[call["name"]].invoke(call["args"])
            elif decision["action"] == "edit":
                # 引数を編集して実行
                result = tool_map[call["name"]].invoke(decision["args"])
            else:  # reject
                result = "ユーザーにより拒否されました"
        else:
            result = tool_map[call["name"]].invoke(call["args"])

        new_messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
    return {"messages": new_messages}


def has_tool_calls(state: MessagesState) -> str:
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "approval"
    return "end"


graph = StateGraph(MessagesState)
graph.add_node("agent", agent_node)
graph.add_node("approval", approval_node)
graph.add_edge(START, "agent")
graph.add_conditional_edges("agent", has_tool_calls, {"approval": "approval", "end": END})
graph.add_edge("approval", "agent")
app = graph.compile(checkpointer=InMemorySaver())

config = {"configurable": {"thread_id": "approval-1"}}

# 1. メール送信を依頼
print("=== ユーザーがメール送信を依頼 ===")
result = app.invoke(
    {"messages": [HumanMessage(content="鈴木さんに『了解しました』と返信して")]},
    config,
)
interrupt_data = result.get("__interrupt__")
print(f"承認待ち: {interrupt_data}")

# 2. 人間が approve を選ぶ
print("\n=== 人間が approve ===")
result = app.invoke(Command(resume={"action": "approve"}), config)
final = result["messages"][-1]
print(f"AI: {final.content}")
