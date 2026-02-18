from dotenv import load_dotenv
import os

from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool
from langchain.agents import create_openai_tools_agent, AgentExecutor

from todoist_api_python.api import TodoistAPI


# Load API keys from environment
load_dotenv()

TODOIST_API_KEY = os.getenv("TODOIST_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not TODOIST_API_KEY:
    raise ValueError("Missing TODOIST_API_KEY in .env file.")
if not GEMINI_API_KEY:
    raise ValueError("Missing GEMINI_API_KEY in .env file.")


# Initialize Todoist client
todoist = TodoistAPI(TODOIST_API_KEY)


# Tools exposed to the agent
@tool
def add_task(task, desc=None):
    """
    Create a new task in Todoist.
    """
    created = todoist.add_task(
        content=task,
        description=desc
    )
    return f"Added task: {created.content}"


@tool
def show_tasks():
    """
    Retrieve current Todoist tasks.
    Returns structured data so the model can format it.
    """
    results_paginator = todoist.get_tasks()
    tasks = []
    for task_list in results_paginator:
        for task in task_list:
            tasks.append(task.content)
    return tasks


tools = [add_task, show_tasks]


# LLM configuration
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=GEMINI_API_KEY,
    temperature=0.3,
)


# System-level instructions to constrain behavior
system_prompt = """
You are a Todoist assistant.

You can:
- Add tasks using the add_task tool.
- Show tasks using the show_tasks tool.

When showing tasks:
- Format them as a bulleted list.
- If no tasks exist, state that clearly.

When adding tasks:
- Confirm what was created.
- Include the description if provided.

Be concise.
""".strip()


# Message structure for each interaction
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    MessagesPlaceholder("history"),
    ("user", "{input}"),
    MessagesPlaceholder("agent_scratchpad"),
])


# Agent decides whether to respond directly or call a tool
agent = create_openai_tools_agent(llm, tools, prompt)

# Executor handles tool-calling loop and final output
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=False,
    max_iterations=5,
    handle_parsing_errors=True,
)


# Maintain conversation history manually
history = []

print("Todoist Agent running. Type 'exit' or 'quit' to stop.\n")

try:
    while True:
        user_input = input("You: ").strip()

        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break

        result = agent_executor.invoke({
            "input": user_input,
            "history": history
        })

        output_text = result["output"]
        print(output_text)

        history.append(HumanMessage(content=user_input))
        history.append(AIMessage(content=output_text))

except KeyboardInterrupt:
    print("\nSession ended.")
