# Agent from Scratch: course code

Notebooks for the course **Agent from Scratch** (LangChain, LangGraph, Deep Agents, MCP, RAG, memory, multi-agent, evals with LangSmith, safety).
Each main lesson teaches one page of the LangChain docs; the notebook here is the code shown in the video, with its real outputs saved.

## How to run

1. Click a notebook's **Open in Colab** link below.
2. Get a Groq API key at console.groq.com and add it in Colab under *Secrets* (the key icon on the left) as `GROQ_API_KEY`. Chapter 12 also uses `LANGSMITH_API_KEY` (smith.langchain.com).
3. Run the cells from the top. Each notebook installs its own pinned packages and writes the helper files it needs, so nothing else has to be downloaded.

Running locally instead: copy `.env.example` to `.env`, fill in the keys, `pip install jupyter`, open the notebook. Never commit `.env`.

Model replies change from run to run, so your numbers can differ a little from the video. The saved outputs are the run shown in the lesson.

## Main notebooks

| Chapter | Notebook |
|---|---|
| Chapter 1: Agent basics: what an agent is | [ch01_agent.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/notebooks/ch01_agent.ipynb) |
| Chapter 2: The LLM (large language model): how it decides | [ch02_llm.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/notebooks/ch02_llm.ipynb)<br>[ch02_model.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/notebooks/ch02_model.ipynb) |
| Chapter 3: Tools: let the model act | [ch03_tools.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/notebooks/ch03_tools.ipynb)<br>[ch03b_tools.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/notebooks/ch03b_tools.ipynb) |
| Chapter 4: MCP (Model Context Protocol): tools from other programs | [ch04_mcp.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/notebooks/ch04_mcp.ipynb)<br>[ch04b_mcp.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/notebooks/ch04b_mcp.ipynb) |
| Chapter 5: The agent loop and LangGraph workflows | [ch05_loop.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/notebooks/ch05_loop.ipynb)<br>[ch05b_patterns.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/notebooks/ch05b_patterns.ipynb)<br>[ch05s_state.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/notebooks/ch05s_state.ipynb) |
| Chapter 6: RAG (retrieval-augmented generation): search your notes | [ch06_knowledge.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/notebooks/ch06_knowledge.ipynb) |
| Chapter 7: Memory: short-term and long-term | [ch07_memory.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/notebooks/ch07_memory.ipynb) |
| Chapter 8: Planning and Deep Agents | [ch08_planning.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/notebooks/ch08_planning.ipynb) |
| Chapter 9: Code, skills and sandboxes | [ch09_code.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/notebooks/ch09_code.ipynb) |
| Chapter 10: Multi-agent systems | [ch10_agents.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/notebooks/ch10_agents.ipynb) |
| Chapter 11: Long tasks and context engineering | [ch11_context.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/notebooks/ch11_context.ipynb) |
| Chapter 12: Evaluation and LangSmith | [ch12_eval.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/notebooks/ch12_eval.ipynb) |
| Chapter 13: Safety and guardrails | [ch13_safety.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/notebooks/ch13_safety.ipynb) |
| Chapter 14: Final project: a habit-data agent | [ch14_project.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/notebooks/ch14_project.ipynb) |

## Extra lessons: other people's notebooks, rerun on Groq

The **N.X** lessons walk through well-known public notebooks to illustrate the theory. Each one here is a copy adapted to run on Groq (model line and a few imports changed); the first cell names the original repo, its license and what was changed. Each folder keeps the original LICENSE file.

Some extras read files next to them (helper code in `src/` or `agents/`, sample data, a pinned copy of a package in `_vendor/`). In Colab, run this first so those files are there, then change to the notebook's folder:

```python
!git clone -q --depth 1 https://github.com/thtv231/build-ai-agent-from-scratch.git
%cd build-ai-agent-from-scratch/extras/ch08x/notebooks   # the folder of the notebook you opened
```

| Folder and notebooks | Original |
|---|---|
| `ch03x` [dummy_agent_library.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/extras/ch03x/hf-agents-course-notebooks/unit1/dummy_agent_library.ipynb)<br>[L4_tools.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/extras/ch03x/lca-langchainV1-essentials/python/L4_tools.ipynb) | Hugging Face Agents Course (Apache-2.0); langchain-ai/lca-langchainV1-essentials (MIT) |
| `ch04x` [L5_tools_with_mcp.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/extras/ch04x/lca-langchainV1-essentials/python/L5_tools_with_mcp.ipynb) | langchain-ai/lca-langchainV1-essentials (MIT) |
| `ch05x` [basic_workflows.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/extras/ch05x/claude-cookbooks/patterns/agents/basic_workflows.ipynb)<br>[evaluator_optimizer.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/extras/ch05x/claude-cookbooks/patterns/agents/evaluator_optimizer.ipynb)<br>[orchestrator_workers.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/extras/ch05x/claude-cookbooks/patterns/agents/orchestrator_workers.ipynb)<br>[agent.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/extras/ch05x/langchain-academy/module-1/agent.ipynb)<br>[router.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/extras/ch05x/langchain-academy/module-1/router.ipynb)<br>[simple-graph.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/extras/ch05x/langchain-academy/module-1/simple-graph.ipynb)<br>[map-reduce.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/extras/ch05x/langchain-academy/module-4/map-reduce.ipynb)<br>[parallelization.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/extras/ch05x/langchain-academy/module-4/parallelization.ipynb)<br>[rewoo.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/extras/ch05x/langgraph/docs/docs/tutorials/rewoo/rewoo.ipynb) | anthropics/claude-cookbooks (MIT); langchain-ai/langchain-academy (MIT); langchain-ai/langgraph (MIT) |
| `ch06x` [guide.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/extras/ch06x/claude-cookbooks/capabilities/retrieval_augmented_generation/guide.ipynb) | anthropics/claude-cookbooks (MIT) |
| `ch07x` [chatbot-summarization.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/extras/ch07x/langchain-academy/module-2/chatbot-summarization.ipynb)<br>[trim-filter-messages.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/extras/ch07x/langchain-academy/module-2/trim-filter-messages.ipynb)<br>[time-travel.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/extras/ch07x/langchain-academy/module-3/time-travel.ipynb)<br>[memory_store.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/extras/ch07x/langchain-academy/module-5/memory_store.ipynb) | langchain-ai/langchain-academy (MIT) |
| `ch08x` [1_todo.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/extras/ch08x/notebooks/1_todo.ipynb)<br>[2_files.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/extras/ch08x/notebooks/2_files.ipynb)<br>[3_subagents.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/extras/ch08x/notebooks/3_subagents.ipynb)<br>[4_full_agent.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/extras/ch08x/notebooks/4_full_agent.ipynb) | langchain-ai/deep-agents-from-scratch (MIT) |
| `ch08x_101` [deep_agents.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/extras/ch08x_101/notebooks/201/deep_agents.ipynb) | langchain-ai/langgraph-101 (MIT) |
| `ch09x` [section_2_harness_engineering.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/extras/ch09x/workshop_modules/module_4/section_2_harness_engineering.ipynb)<br>[section_3_orchestration_and_verification.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/extras/ch09x/workshop_modules/module_4/section_3_orchestration_and_verification.ipynb) | langchain-ai/langsmith-agent-lifecycle-workshop (Apache-2.0) |
| `ch10x` [Orchestrating_agents.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/extras/ch10x/Orchestrating_agents.ipynb) | openai/openai-cookbook (MIT) |
| `ch11x` [context_engineering_tools.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/extras/ch11x/claude-cookbooks/tool_use/context_engineering/context_engineering_tools.ipynb) | anthropics/claude-cookbooks (MIT) |
| `ch12x` [bonus_align_llm_judge.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/extras/ch12x/workshop_modules/module_2/bonus_align_llm_judge.ipynb) | langchain-ai/langsmith-agent-lifecycle-workshop (Apache-2.0) |
| `ch12x_afs` [evaluation.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/extras/ch12x_afs/notebooks/evaluation.ipynb) | langchain-ai/agents-from-scratch (MIT) |
| `ch13x` [102_middleware.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/extras/ch13x/langgraph-101/notebooks/101/102_middleware.ipynb)<br>[How_to_use_guardrails.ipynb](https://colab.research.google.com/github/thtv231/build-ai-agent-from-scratch/blob/main/extras/ch13x/openai-cookbook/examples/How_to_use_guardrails.ipynb) | langchain-ai/langgraph-101 (MIT); openai/openai-cookbook (MIT) |

## License

Course code: MIT (see LICENSE). Adapted notebooks in `extras/` keep their original licenses (MIT or Apache-2.0), in each folder's LICENSE file.
