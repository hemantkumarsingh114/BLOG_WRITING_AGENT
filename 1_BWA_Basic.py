from __future__ import annotations

import re
import os
import operator
from pathlib import Path
from dotenv import load_dotenv
from langgraph.types import Send
from pydantic import BaseModel, Field
from typing import TypedDict, List, Annotated
from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage

load_dotenv()

# Set Project Name:
os.environ['LANGCHAIN_PROJECT'] = 'BLOG_WRITING_AGENT'

# 1) Pydantic Model
class Task(BaseModel):
    id: int
    title: str
    brief: str = Field(..., description="What to cover")

class Plan(BaseModel):
    blog_title: str
    tasks: List[Task]

# 2) Define Graph State (Shared State for Workers)
class State(TypedDict):
    topic: str
    plan: Plan
    # reducer: results from workers get concatenated automatically
    sections: Annotated[List[str], operator.add]
    final: str

# 3) LLM
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")


# 4) Defining Node Functions (Graph Workers)
def orchestrator(state: State) -> dict:

    plan = llm.with_structured_output(Plan).invoke(
        [
            SystemMessage(content=("Create a blog plan with 5-7 sections on the following topic.")),
            HumanMessage(content=f"Topic: {state['topic']}"),
        ]
    )
    return {"plan": plan}


def fanout(state: State):
    return [Send("worker", {"task": task, "topic": state["topic"], "plan": state["plan"]})
            for task in state["plan"].tasks]


def worker(payload: dict) -> dict:

    # payload contains what we sent
    task = payload["task"]
    topic = payload["topic"]
    plan = payload["plan"]

    blog_title = plan.blog_title

    response = llm.invoke(
        [
            SystemMessage(content="Write one clean Markdown section."),
            HumanMessage(
                content=(
                    f"Blog: {blog_title}\n"
                    f"Topic: {topic}\n\n"
                    f"Section: {task.title}\n"
                    f"Brief: {task.brief}\n\n"
                    "Return only the section content in Markdown."
                )
            ),
        ]
    )

    content = response.content

    if isinstance(content, list):
        section_md = "".join(block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ).strip()
    else:
        section_md = content.strip()

    return {"sections": [section_md]}


def reducer(state: State) -> dict:

    title = state["plan"].blog_title
    body = "\n\n".join(state["sections"]).strip()

    final_md = f"# {title}\n\n{body}\n"

    # Save Blog to Markdown File
    safe_title = re.sub(r'[<>:"/\\|?*]', '_', title)
    filename = safe_title.lower().replace(" ", "_") + ".md"

    output_path = Path(__file__).resolve().parent / filename

    written = output_path.write_text(final_md, encoding="utf-8")

    print("Sections received:", len(state["sections"]))
    print("Characters written:", written)
    print("File location:", output_path.resolve())

    return {"final": final_md}


# 5) Build and Compile the LangGraph (Workflow Architecture)
g = StateGraph(State)

g.add_node("orchestrator", orchestrator)
g.add_node("worker", worker)
g.add_node("reducer", reducer)

g.add_edge(START, "orchestrator")
g.add_conditional_edges("orchestrator", fanout, ["worker"])
g.add_edge("worker", "reducer")
g.add_edge("reducer", END)

app = g.compile()
#print(app.get_graph().draw_ascii())


# 6) Invoke Graph and Display Blog
out = app.invoke({"topic": "Write a blog on Artificial Intelligence", "sections": []})
print(out["final"])