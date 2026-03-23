import os
from uuid import uuid4
from typing import Any, Dict, List
import yaml
import mlflow
from mlflow.pyfunc import ResponsesAgent
from mlflow.types.responses import ResponsesAgentRequest, ResponsesAgentResponse, OutputItem
from langchain.agents import create_agent
from databricks_langchain import ChatDatabricks, VectorSearchRetrieverTool
from langgraph.checkpoint.memory import InMemorySaver

def _load_config(path: str = 'agent-config.yaml') -> Dict[str, Any]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Config file not found at path :'{path}'")
    with open(path,"r",encoding='utf-8') as f:
        cfg = yaml.safe_load(f) or {}
    llm_endpoint = cfg.get("llm_endpoint_name")
    vs =cfg.get("vector_search",{}) or {}
    index_name = vs.get("index_name")
    num_results = int(vs.get("num_results", 3))
    if not llm_endpoint:
        raise ValueError("Missing llm_endpoint_name in yaml file")
    if not index_name:
        raise ValueError("Missing index_name in yaml file")
    return {
        "llm_endpoint_name":llm_endpoint,
        "index_name":index_name,
        "num_results":num_results,
    }
def build_agent(llm_endpoint:str, index_name:str, num_results: int = 3):
    model=ChatDatabricks(
        endpoint=llm_endpoint,
        max_tokens=500
    )
    vs_tool = VectorSearchRetrieverTool(
        name = 'Databricks Performance Knowledge base',
        index_name=index_name,
        num_results=num_results,
        description = "Use this tool to answer questions about Databricks Performance."
    )
    checkpointer = InMemorySaver()
    system_prompt = (
        "You are a helpful assistant that answers questions about Databricks Performance. Respond in a concise manner."
        "Use the information from the Databricks Performance Knowledge base to answer the question. "
        "If the question is not related to Databricks Performance, just say that you don't know."
    )
    agent = create_agent(
        model = model,
        tools = [vs_tool],
        system_prompt = system_prompt,
        checkpointer = checkpointer
    )
    return agent
def _last_user_text(messages: List[Dict[str, Any]]) -> str:
    user_msgs = [m for m in messages if (m.get("role")=="user")]
    return str(user_msgs[-1].get("content","")) if user_msgs else str(messages[-1].get("content",""))

class LangChainResponsesAgent(ResponsesAgent):
    def __init__(self):
        cfg = _load_config()
        self._cfg = cfg
        self._agent = build_agent(
            llm_endpoint=cfg["llm_endpoint_name"],
            index_name=cfg["index_name"],
            num_results=cfg["num_results"]
        )
    def create_text_output_item(self, text, uid):
        return OutputItem(
            id=uid,
            type="message",
            role="assistant",
            content=[{
                "type": "output_text",  # Changed from "text" to "output_text"
                "text": text
            }]
        )
    def predict(self, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
        msgs = [m.model_dump() for m in request.input]
        _ = _last_user_text(msgs) if msgs else ""
        thread_id = f"oka-{uuid4()}"
        result = self._agent.invoke(
            {"messages": msgs},
            config={"configurable": {"thread_id": thread_id}},
        )
        try:
            text = result["messages"][-1].content
        except Exception:
            text = str(result)
        return ResponsesAgentResponse(
            output=[self.create_text_output_item(text, str(uuid4()))],
            custom_outputs = request.custom_inputs
        )
AGENT = LangChainResponsesAgent()
mlflow.models.set_model(AGENT)
