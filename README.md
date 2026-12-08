# LangGraph Learning

A collection of practical Python projects using [LangGraph](https://langchain-ai.github.io/langgraph/) and LangChain. The repository progresses from single-node state graphs to branching workflows, structured outputs, persistence, tool usage, and multi-agent patterns.

## Projects

| Projects | Concepts demonstrated |
| --- | --- |
| [BMI Calculator](bmi_calc.py) | Typed state, a single graph node, and graph execution |
| [Quadratic Equation](quad_eqn.py) | Sequential nodes and conditional routing based on the discriminant |
| [Cricket Statistics](cricket_calc_agent.py) | Parallel graph branches and combining results in one node |
| [Simple Chat Bot](simple_chat_bot.py) | Conversational memory, threaded state, and Groq chat models |
| [Persistence Checkpointer](persistence_checkpointer.py) | Saving graph state with `InMemorySaver` |
| [Review Handling](review_handling.py) | Structured LLM output and sentiment-based conditional routing |
| [Essay Evaluation](essay_eval_agent.py) | Parallel evaluators, Pydantic schemas, and aggregated scores |
| [X Post Generator](X_post_generator.py) | Iterative generation, evaluation, optimization, and conditional termination |
| [Travel Plan Agent](travel_plan_agent.py) | Sequential agents, Tavily web search, AviationStack, and Groq |
| [Agent Test](agent_test.py) | Deep Agents sub-agent configuration with an OpenAI-compatible model |


## Requirements

- Python 3.10
- A virtual environment
- API keys for the services used by the script you run

The projects use packages such as `langgraph`, `langchain-groq`, `deepagents`, `python-dotenv`, `pydantic`, `tavily-python`, and `requests`.

API key usage:

- Groq is used by the chat, review, essay, travel, and X-post examples.
- Tavily is used by the travel agent for hotel search.
- AviationStack is used by the travel agent for flight data.
- OpenAI or an OpenAI-compatible endpoint is used by [agent_test.py](agent_test.py).

## Running an Project

Run a script from the project root:

```powershell
python bmi_calc.py
python cricket_calc_agent.py
python essay_eval_agent.py
python travel_plan_agent.py
python simple_chat_bot.py
```


## Concepts

### LangGraph Fundamentals

- **State:** Representing the data used by a graph with typed Python structures.
- **Nodes:** Building independent functions that read and update graph state.
- **Edges:** Connecting nodes in a fixed sequence to control execution.
- **Graph compilation:** Turning a graph definition into an executable application.
- **Graph invocation:** Passing initial state into a compiled workflow and retrieving the result.
- **TypedDict state:** Describing the state fields expected by nodes.
- **Pydantic models:** Defining validated structured output for LLM responses.
- **Reducers:** Using `Annotated` fields and `operator.add` to combine values from parallel nodes.

### Graph Routing

- **Conditional edges:** Choosing the next node based on the current state or LLM output.
- **Parallel execution:** Starting several nodes from the same state and collecting their results.
- **Branch routing:** Sending an application through different paths according to classification or calculated conditions.
- **Loops:** Repeating generation and evaluation until an output is approved or an iteration limit is reached.
- **START and END nodes:** Defining clear entry and termination points for workflows.

### Agentic AI Patterns

- **LLM-powered agents:** Giving language models a defined role and prompting them to complete tasks.
- **Prompt engineering:** Writing role, task, formatting, constraint, and evaluation instructions.
- **Structured generation:** Returning scores, feedback, sentiment, tone, and urgency in predictable schemas.
- **Tool-using agents:** Combining external search and API tools with an LLM.
- **Multi-node workflows:** Dividing travel planning, essay evaluation, and review handling into specialized stages.
- **Self-evaluation:** Reviewing, scoring, or critiquing an agent's output before finalizing it.
- **Iteration and optimization:** Improving generated content based on feedback.
- **Sub-agent configuration:** Designing delegated agents for larger agent systems.


This repository is my practical learning workspace for developing stronger foundations in LangGraph, LangChain, and agentic AI application design.

