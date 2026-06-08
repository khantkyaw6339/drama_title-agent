import os
from typing import TypedDict, List

from fastapi import FastAPI
from pydantic import BaseModel

from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command

# ======================================
# LLM
# ======================================

llm = ChatGroq(
    api_key=os.environ["GROQ_API_KEY"],
    model="llama-3.3-70b-versatile"
)

# ======================================
# STATE
# ======================================

class State(TypedDict):
    genre: str
    current_title: str
    title_versions: List[str]
    critic_feedback: str
    approved: bool

# ======================================
# NODES
# ======================================

def title_generator(state: State):
    prompt = f"""
Generate a creative and memorable story title.

Genre:
{state['genre']}

Return only the title.
"""

    response = llm.invoke(prompt)

    title = response.content.strip()

    versions = state.get("title_versions", [])
    versions.append(title)

    return {
        "current_title": title,
        "title_versions": versions,
    }


def critic_node(state: State):
    prompt = f"""
Review this title:

{state['current_title']}

Criteria:
- Creative
- Memorable
- Fits genre

Return:

PASS: feedback

or

FAIL: feedback
"""

    response = llm.invoke(prompt)

    return {
        "critic_feedback": response.content.strip()
    }


def human_approval_node(state: State):

    user_input = interrupt(
        {
            "title": state["current_title"],
            "feedback": state["critic_feedback"],
            "message": "Approve? (yes/retry)"
        }
    )

    if str(user_input).lower() == "retry":
        return {"approved": False}

    return {"approved": True}


def route_after_human(state: State):

    if state["approved"]:
        return END

    return "generator"

# ======================================
# GRAPH
# ======================================

builder = StateGraph(State)

builder.add_node("generator", title_generator)
builder.add_node("critic", critic_node)
builder.add_node("human", human_approval_node)

builder.add_edge(START, "generator")

builder.add_edge("generator", "critic")

builder.add_conditional_edges(
    "critic",
    lambda state: (
        "human"
        if "PASS" in state["critic_feedback"].upper()
        else "generator"
    ),
)

builder.add_conditional_edges(
    "human",
    route_after_human
)

checkpointer = MemorySaver()

graph = builder.compile(
    checkpointer=checkpointer
)

# ======================================
# FASTAPI
# ======================================

app = FastAPI(
    title="LangGraph Title Generator"
)

# ======================================
# REQUEST MODELS
# ======================================

class StartRequest(BaseModel):
    genre: str
    thread_id: str


class ResumeRequest(BaseModel):
    thread_id: str
    action: str


# ======================================
# START WORKFLOW
# ======================================

@app.post("/start")
def start_workflow(req: StartRequest):

    result = graph.invoke(
        {
            "genre": req.genre,
            "title_versions": [],
            "approved": False,
        },
        config={
            "configurable": {
                "thread_id": req.thread_id
            }
        }
    )

    return result


# ======================================
# RESUME WORKFLOW
# ======================================

@app.post("/resume")
def resume_workflow(req: ResumeRequest):

    result = graph.invoke(
        Command(resume=req.action),
        config={
            "configurable": {
                "thread_id": req.thread_id
            }
        }
    )

    return result


# ======================================
# GET STATE
# ======================================

@app.get("/state/{thread_id}")
def get_state(thread_id: str):

    state = graph.get_state(
        {
            "configurable": {
                "thread_id": thread_id
            }
        }
    )

    return state.values


# ======================================
# DELETE THREAD
# ======================================

@app.delete("/thread/{thread_id}")
def delete_thread(thread_id: str):

    checkpointer.delete_thread(thread_id)

    return {
        "status": "deleted",
        "thread_id": thread_id
    }


# ======================================
# ROOT
# ======================================

@app.get("/")
def root():

    return {
        "message": "LangGraph Agent Running"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)