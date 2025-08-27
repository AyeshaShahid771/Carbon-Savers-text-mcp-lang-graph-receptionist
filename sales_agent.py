import asyncio
import json
import os
from typing import Annotated, AsyncGenerator, List

from dotenv import load_dotenv
from langchain_core.messages import AIMessageChunk, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, StateGraph, add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from pydantic import BaseModel

# --- ENV and Config ---
env_path = os.path.join(os.path.dirname(__file__), "..", ".env")
if os.path.exists(env_path):
    load_dotenv(env_path)
else:
    load_dotenv()

PROMPT_PATH = os.path.join(os.path.dirname(__file__), "sales_representative_prompt.txt")
MCP_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "mcp_config.json")


def load_prompt():
    with open(PROMPT_PATH, "r", encoding="utf-8") as f:
        return f.read()


def load_mcp_config():
    with open(MCP_CONFIG_PATH, "r", encoding="utf-8") as f:
        config_json = json.load(f)
    return config_json.get("mcpServers", config_json)


# --- Agent State ---
class AgentState(BaseModel):
    messages: Annotated[List, add_messages]


# --- Build Agent Graph ---
def build_agent_graph(tools: List = []):
    system_prompt = load_prompt()
    groq_api_key = os.getenv("GROQ_API_KEY")
    llm = ChatGroq(
        api_key=groq_api_key,
        model="meta-llama/llama-4-scout-17b-16e-instruct",
        temperature=0.7,
    )
    if tools:
        llm = llm.bind_tools(tools)

    def assistant(state: AgentState) -> AgentState:
        response = llm.invoke([SystemMessage(content=system_prompt)] + state.messages)
        state.messages.append(response)
        return state

    builder = StateGraph(AgentState)
    builder.add_node("SalesAgent", assistant)
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "SalesAgent")
    builder.add_conditional_edges("SalesAgent", tools_condition)
    builder.add_edge("tools", "SalesAgent")
    return builder.compile(checkpointer=MemorySaver())


# --- Stream Graph Response with Tool Call Display ---
async def stream_graph_response(
    input: AgentState, graph: StateGraph, config: dict = {}
) -> AsyncGenerator[str, None]:
    async for message_chunk, metadata in graph.astream(
        input=input, stream_mode="messages", config=config
    ):
        if isinstance(message_chunk, AIMessageChunk):
            if message_chunk.response_metadata:
                finish_reason = message_chunk.response_metadata.get("finish_reason", "")
                if finish_reason == "tool_calls":
                    yield "\n\n"
            if message_chunk.tool_call_chunks:
                tool_chunk = message_chunk.tool_call_chunks[0]
                tool_name = tool_chunk.get("name", "")
                if tool_name:
                    yield f"\n\n<tool:{tool_name}>\n\n"
            else:
                yield message_chunk.content
            continue


# --- Main Conversation Loop ---
async def main():
    mcp_config = load_mcp_config()
    async with MultiServerMCPClient(connections=mcp_config) as client:
        tools = await client.get_tools()
        graph = build_agent_graph(tools=tools)
        graph_config = {"configurable": {"thread_id": "1"}}
        messages = []
        while True:
            user_input = input("\nCustomer: ")
            if user_input.strip().lower() in ["quit", "exit"]:
                break
            messages.append(HumanMessage(content=user_input))
            print("\nAssistant:")
            async for response in stream_graph_response(
                input=AgentState(messages=messages), graph=graph, config=graph_config
            ):
                print(response, end="", flush=True)
            # Optionally, append AI message to messages if you want to keep full history


if __name__ == "__main__":
    import nest_asyncio

    nest_asyncio.apply()
    asyncio.run(main())
