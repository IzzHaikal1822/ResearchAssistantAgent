
import os
import sqlite3
from pathlib import Path
from typing import TypedDict, Annotated

from dotenv import load_dotenv
from groq import Groq
from tavily import TavilyClient

from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.sqlite import SqliteSaver


# =====================================================
# 1. CONFIGURATION
# =====================================================

# Load API keys from the .env file
load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")
tavily_api_key = os.getenv("TAVILY_API_KEY")

if not groq_api_key:
    raise ValueError("GROQ_API_KEY is missing from .env")

if not tavily_api_key:
    raise ValueError("TAVILY_API_KEY is missing from .env")

# Connect to AI model and web search service
groq_client = Groq(api_key=groq_api_key)

tavily_client = TavilyClient(api_key=tavily_api_key)

MODEL_NAME = "openai/gpt-oss-120b"

DOCUMENT_FOLDER = (
    Path(__file__).resolve().parent.parent / "documents"
)


# =====================================================
# 2. DEFINE THE AGENT STATE
# =====================================================

class AgentState(TypedDict, total=False):

    # Conversation history
    messages: Annotated[list, add_messages]

    # Research information
    research_plan: str
    web_results: list
    document_results: list

    # Agent decision
    enough_information: bool
    attempts: int

    # Final output and errors
    answer: str
    errors: list


# =====================================================
# 3. HELPER FUNCTION: CALL THE AI MODEL
# =====================================================

def ask_ai(prompt):

    response = groq_client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.3
    )

    return response.choices[0].message.content


def get_conversation_history(messages):

    history = []

    for message in messages[-10:]:

        if isinstance(message, HumanMessage):
            role = "User"

        elif isinstance(message, AIMessage):
            role = "Assistant"

        else:
            continue

        history.append(
            role + ": " + str(message.content)
        )

    return "\n".join(history)


# =====================================================
# 4. TOOL 1: WEB SEARCH
# =====================================================

def web_search_tool(query):

    print("\n[TOOL CALLED] Web Search Tool")

    response = tavily_client.search(
        query=query,
        max_results=5
    )

    results = []

    for item in response.get("results", []):

        results.append({
            "title": item.get("title", "Untitled"),
            "url": item.get("url", ""),
            "content": item.get("content", "")
        })

    return results


# =====================================================
# 5. TOOL 2: DOCUMENT RETRIEVAL
# =====================================================

def document_retrieval_tool(query):

    print("\n[TOOL CALLED] Document Retrieval Tool")

    results = []

    # Convert search query into individual keywords
    keywords = set(query.lower().split())

    # Check every text document in the folder
    for file_path in DOCUMENT_FOLDER.glob("*.txt"):

        with open(file_path, "r", encoding="utf-8") as file:
            content = file.read()

        # Count matching keywords
        document_words = set(content.lower().split())

        score = len(keywords.intersection(document_words))

        if score > 0:

            results.append({
                "title": file_path.name,
                "content": content,
                "score": score,
                "source": str(file_path)
            })

    # Return the most relevant documents first
    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results[:3]


# =====================================================
# 6. NODE 1: PLANNER
# =====================================================

def planner_node(state):

    print("\n[NODE] Planner")

    history = get_conversation_history(
        state.get("messages", [])
    )

    prompt = f"""
    You are a research planning assistant.

    Read the conversation and understand the user's
    latest question in the context of previous turns.

    Create a short research plan with 2 to 3 search
    questions.

    Do not answer the research question yet.

    Conversation:
    {history}
    """

    try:

        plan = ask_ai(prompt)

    except Exception as error:

        print("Planner error:", error)

        plan = (
            "Research the user's latest question and "
            "find relevant supporting information."
        )

    return {
        "research_plan": plan
    }


# =====================================================
# 7. NODE 2: RESEARCHER
# =====================================================

def researcher_node(state):

    print("\n[NODE] Researcher")

    messages = state.get("messages", [])

    history = get_conversation_history(messages)

    query = history + "\nResearch plan:\n" + state.get(
        "research_plan", ""
    )

    web_results = []
    document_results = []
    errors = []

    # Call the first tool
    try:

        web_results = web_search_tool(query)

    except Exception as error:

        errors.append("Web search failed: " + str(error))

        print("Web search error:", error)

    # Call the second tool
    try:

        document_results = document_retrieval_tool(query)

    except Exception as error:

        errors.append(
            "Document retrieval failed: " + str(error)
        )

        print("Document retrieval error:", error)

    return {
        "web_results": web_results,
        "document_results": document_results,
        "errors": errors,
        "attempts": state.get("attempts", 0) + 1
    }


# =====================================================
# 8. NODE 3: EVALUATOR
# =====================================================

def evaluator_node(state):

    print("\n[NODE] Evaluator")

    web_results = state.get("web_results", [])
    document_results = state.get("document_results", [])

    # Check whether at least one tool returned information
    enough = (
        len(web_results) > 0
        or len(document_results) > 0
    )

    return {
        "enough_information": enough
    }


# =====================================================
# 9. CONDITIONAL ROUTING
# =====================================================

def route_after_evaluation(state):

    if (
        not state.get("enough_information", False)
        and state.get("attempts", 0) < 2
    ):

        print("\n[ROUTING] Insufficient results. Retry.")

        return "research"

    print("\n[ROUTING] Continue to final response.")

    return "respond"


# =====================================================
# 10. NODE 4: RESPONDER
# =====================================================

def responder_node(state):

    print("\n[NODE] Responder")

    history = get_conversation_history(
        state.get("messages", [])
    )

    web_results = state.get("web_results", [])
    document_results = state.get("document_results", [])

    # Prepare web research information
    web_information = ""

    for item in web_results:

        web_information += f"""
        Title: {item['title']}
        URL: {item['url']}
        Content: {item['content']}
        """

    # Prepare document research information
    document_information = ""

    for item in document_results:

        document_information += f"""
        Document: {item['title']}
        Content: {item['content']}
        """

    errors = state.get("errors", [])

    prompt = f"""
    You are an academic research assistant.

    Answer the user's latest question using the
    conversation history and research information.

    Instructions:
    1. Give a clear and organised answer.
    2. Use simple and understandable language.
    3. Do not invent facts or sources.
    4. Include source URLs when available.
    5. Distinguish web sources from local documents.
    6. If information is insufficient, explain this.
    7. Use previous conversation context when answering
       follow-up questions.

    Conversation:
    {history}

    WEB RESEARCH:
    {web_information}

    LOCAL DOCUMENT RESEARCH:
    {document_information}

    TOOL ERRORS:
    {errors}
    """

    try:

        answer = ask_ai(prompt)

    except Exception as error:

        print("Responder error:", error)

        answer = (
            "I could not generate the AI response because "
            "the language model encountered an error. "
            "Please try again."
        )

    print("\n[FINAL ANSWER]\n")

    print(answer)

    return {
        "answer": answer,
        "messages": [AIMessage(content=answer)]
    }


# =====================================================
# 11. BUILD THE LANGGRAPH WORKFLOW
# =====================================================

workflow = StateGraph(AgentState)

# Register all four nodes
workflow.add_node("planner", planner_node)
workflow.add_node("researcher", researcher_node)
workflow.add_node("evaluator", evaluator_node)
workflow.add_node("responder", responder_node)

# Connect the nodes
workflow.add_edge(START, "planner")
workflow.add_edge("planner", "researcher")
workflow.add_edge("researcher", "evaluator")

# Conditional edge
workflow.add_conditional_edges(
    "evaluator",
    route_after_evaluation,
    {
        "research": "researcher",
        "respond": "responder"
    }
)

workflow.add_edge("responder", END)


# =====================================================
# 12. ENABLE STATE PERSISTENCE
# =====================================================

# SQLite stores the agent's conversation checkpoints
connection = sqlite3.connect(
    "checkpoints.sqlite",
    check_same_thread=False
)

checkpointer = SqliteSaver(connection)

checkpointer.setup()

# Compile the graph with the checkpointer
app = workflow.compile(
    checkpointer=checkpointer
)


# =====================================================
# 13. RUN THE AGENT
# =====================================================

def main():

    # Reuse the same thread ID for this conversation
    config = {
        "configurable": {
            "thread_id": "research_session_001"
        }
    }

    print("=" * 50)
    print("     RESEARCH ASSISTANT AGENT")
    print("=" * 50)

    print("Type 'exit' to end the conversation.\n")

    while True:

        question = input("\nYou: ").strip()

        if question.lower() == "exit":
            print("Goodbye!")
            break

        if not question:
            print("Please enter a research question.")
            continue

        try:

            result = app.invoke(
                {
                    "messages": [
                        HumanMessage(content=question)
                    ]
                },
                config=config
            )

            print("\nAgent:", result["answer"])

        except Exception as error:

            print("\nAn unexpected error occurred:", error)

            print("Please try again.")


if __name__ == "__main__":

    main()
