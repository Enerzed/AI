from pathlib import Path
from typing import TypedDict, Literal

from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda
from langchain_community.retrievers import BM25Retriever
from langgraph.graph import StateGraph, START, END


_MANUAL = Path(__file__).parent / "knowledge" / "manual.en.md"
_TEXT = _MANUAL.read_text(encoding="utf-8") if _MANUAL.exists() else ""


def _split(text: str) -> list[str]:
    out, cur = [], []
    for line in text.splitlines():
        if line.startswith("#") and cur:
            out.append("\n".join(cur).strip())
            cur = []
        cur.append(line)
    if cur:
        out.append("\n".join(cur).strip())
    return [s for s in out if s]


_DOCS = [Document(page_content=s) for s in _split(_TEXT)]
_RETRIEVER = BM25Retriever.from_documents(_DOCS, k=4) if _DOCS else None

# LCEL-цепочка: retriever → склейка Document'ов в единую строку контекста
_SEARCH = (
    _RETRIEVER
    | RunnableLambda(lambda docs: "\n\n".join(d.page_content for d in docs))
) if _RETRIEVER else None


def search(query: str) -> str:
    """Тонкая обёртка: пустой запрос — пустой контекст; иначе invoke цепочки."""
    if not _SEARCH or not query.strip():
        return ""
    return _SEARCH.invoke(query)


# ─────────────── Состояние и структура ───────────────
class ConfigState(TypedDict):
    user_request: str
    plan: str
    full_config: str
    critique: dict
    retry_count: int


class CriticVerdict(BaseModel):
    passed: bool
    issues: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)


def _prompt(name: str) -> str:
    return (Path(__file__).parent / "prompts" / f"{name}.txt").read_text(encoding="utf-8")


PLANNER = ChatPromptTemplate.from_messages([
    ("system", _prompt("planner")),
    ("human", "Request: {user_request}"),
])

CODER = ChatPromptTemplate.from_messages([
    ("system", _prompt("coder")),
    ("human", "Plan:\n{plan}\n\nTemplate:\n{template}\n\nCritic feedback:\n{feedback}"),
])

CRITIC = ChatPromptTemplate.from_messages([
    ("system", _prompt("critic")),
    ("human", "Config:\n{config}"),
])

LLM = ChatOllama(model="gemma4:e2b-mlx", temperature=1.0)
CRITIC_CHAIN = CRITIC | ChatOllama(
    model="gemma4:e2b-mlx", temperature=0.0
).with_structured_output(CriticVerdict)

MAX_RETRIES = 2

CONFIG_TEMPLATE = """ISP_INTERFACE="{isp_interface}"

NFQWS_BASE_ARGS="--fastpath-workaround=auto
                 --lua-init=@/opt/etc/nfqws2/lua/zapret-lib.lua
                 --lua-init=@/opt/etc/nfqws2/lua/zapret-antidpi.lua
                 --lua-init=@/opt/etc/nfqws2/lua/zapret-auto.lua
                 --blob=quic_initial:@/opt/etc/nfqws2/blobs/quic_initial.bin
                 --blob=quic_initial2:@/opt/etc/nfqws2/blobs/quic_initial2.bin
                 --blob=tls_clienthello:@/opt/etc/nfqws2/blobs/tls_clienthello.bin
                 --blob=tls_clienthello2:@/opt/etc/nfqws2/blobs/tls_clienthello2.bin
                 --blob=stun2:@/opt/etc/nfqws2/blobs/stun2.bin
                 --blob=zero64:@/opt/etc/nfqws2/blobs/zero64.bin{extra_blobs}"

NFQWS_ARGS="--filter-tcp={tcp_ports} {tcp_strategies}"

NFQWS_ARGS_QUIC="--filter-udp={quic_ports} {quic_strategies}"

NFQWS_ARGS_UDP="--filter-udp={udp_filter_ports} {udp_strategies}"

MODE_ALL="--hostlist-exclude=/opt/etc/nfqws2/lists/exclude.list --ipset-exclude=/opt/etc/nfqws2/lists/ipset_exclude.list"
MODE_LIST="--hostlist=/opt/etc/nfqws2/lists/user.list $MODE_ALL"
MODE_AUTO="$MODE_LIST --hostlist-auto=/opt/etc/nfqws2/lists/auto.list --hostlist-auto-debug=/opt/var/log/nfqws2.log"

NFQWS_EXTRA_ARGS="{mode}"

NFQWS_ARGS_IPSET="--ipset=/opt/etc/nfqws2/lists/ipset.list --ipset-exclude=/opt/etc/nfqws2/lists/ipset_exclude.list"

NFQWS_ARGS_CUSTOM="{custom_strategies}"

IPV6_ENABLED={ipv6_enabled}

TCP_PORTS={tcp_ports}

UDP_PORTS={udp_ports}

POLICY_NAME="nfqws"
POLICY_EXCLUDE=0

LOG_LEVEL=0
LOG_DEBUG_PATH="@/opt/var/log/nfqws2-debug.log"

NFQUEUE_NUM=300
USER=nobody
CONFIG_VERSION=1
"""


def planner_node(state: ConfigState) -> dict:
    result = (PLANNER | LLM).invoke({
        "manual": search(state["user_request"]),
        "user_request": state["user_request"],
    })
    return {"plan": result.content, "retry_count": 0}


def coder_node(state: ConfigState) -> dict:
    critique = state.get("critique") or {}
    feedback = ""
    if not critique.get("passed"):
        feedback = (
            f"Issues: {critique.get('issues')}\n"
            f"Recommendations: {critique.get('recommendations')}"
        )
    result = (CODER | LLM).invoke({
        "manual": search(state["plan"]),
        "plan": state["plan"],
        "template": CONFIG_TEMPLATE,
        "feedback": feedback,
    })
    return {"full_config": result.content}


def critic_node(state: ConfigState) -> dict:
    verdict = CRITIC_CHAIN.invoke({
        "manual": search(state["full_config"]),
        "config": state["full_config"],
    })
    return {
        "critique": verdict.model_dump(),
        "retry_count": state.get("retry_count", 0) + 1,
    }


def route_after_critic(state: ConfigState) -> Literal["coder", "__end__"]:
    if state["critique"].get("passed"):
        return "__end__"
    if state.get("retry_count", 0) >= MAX_RETRIES:
        return "__end__"
    return "coder"


builder = StateGraph(ConfigState)
builder.add_node("planner", planner_node)
builder.add_node("coder", coder_node)
builder.add_node("critic", critic_node)
builder.add_edge(START, "planner")
builder.add_edge("planner", "coder")
builder.add_edge("coder", "critic")
builder.add_conditional_edges("critic", route_after_critic, {"coder": "coder", "__end__": END})

graph = builder.compile()