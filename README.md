
# Research Assistant Agent using LangGraph

## 1. Project Overview

This project implements an AI-powered Research Assistant
using Python and LangGraph.

The agent accepts research topics, creates a research
plan, retrieves information from the internet and local
documents, and generates answers with sources.

It also maintains conversation history using LangGraph
checkpointing and SQLite.

## 2. Features

- Research topic input
- AI-powered research planning
- Web search using Tavily
- Local document retrieval
- Four-node LangGraph architecture
- Conditional routing
- Multi-turn conversation support
- SQLite state persistence
- Error handling
- Source references in generated answers

## 3. Technologies Used

- Python
- LangGraph
- Groq API
- Tavily Search API
- SQLite
- VS Code

## 4. Project Structure

ResearchAssistantAgent/
- documents/
  - ai_healthcare.txt
  - ai_education.txt
- src/
  - main.py
- .env
- .gitignore
- requirements.txt
- README.md

## 5. Installation

### Step 1: Clone the repository

git clone YOUR_GITHUB_REPOSITORY_URL

### Step 2: Enter the project directory

cd ResearchAssistantAgent

### Step 3: Create a virtual environment

python -m venv venv

### Step 4: Activate the environment

Windows:

venv\Scripts\activate

### Step 5: Install dependencies

pip install -r requirements.txt

### Step 6: Configure API keys

Create a .env file in the project root.

Add:

GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key

### Step 7: Run the application

python src/main.py

## 6. Agent Architecture

The agent consists of four nodes:

1. Planner: Creates a research plan.
2. Researcher: Calls web search and document
   retrieval tools.
3. Evaluator: Checks research sufficiency.
4. Responder: Generates the final answer.

The evaluator uses conditional routing to determine
whether additional research is necessary.

## 7. State Persistence

SQLite is used as the LangGraph checkpointer.

The application uses a consistent thread ID to maintain
conversation history across multiple interactions.

## 8. Research Tools

Tool 1: Tavily Web Search

Retrieves relevant information from internet sources.

Tool 2: Local Document Retrieval

Searches text documents stored in the documents folder
using keyword matching.

## 9. Error Handling

The application catches tool errors and continues
processing when possible.

If research results are unavailable, the evaluator
allows another research attempt before generating
a response explaining the limitations.

## 10. Example Usage

Research the applications of AI in healthcare.

Follow-up:

Explain the second application in more detail.

## 11. Limitations

- Document retrieval uses simple keyword matching.
- Search quality depends on external API availability.
- Generated answers require source verification.
- SQLite persistence is intended for a local prototype.

## 12. Future Improvements

- Implement vector database retrieval.
- Add PDF document processing.
- Improve research relevance evaluation.
- Add a graphical user interface.
- Support multiple conversation sessions.
