# Mnemo

**Self-updating long-term memory for LLM agents.**

LLM agents forget everything when the chat window closes. **Mnemo** gives them a memory that
*learns, corrects itself and forgets* — like ChatGPT's memory feature, but open, inspectable and
free to run.

**[Try the live demo](https://mnemo-memory.streamlit.app)** (free tier; it may take ~30 seconds
to wake up if nobody has used it recently).

![Mnemo web demo: the user says they no longer like pizza; the memory panel deletes "Likes pizza" and adds "Likes pasta", and a fresh conversation recalls it](docs/demo.gif)

A real session (terminal client, `openai/gpt-oss-120b` on Groq, replies shortened):

```
you> My name is Dave and I love pizza. I also like building automations.
bot> Nice to meet you, Dave! How can I assist you today?
  [ADD] Name is Dave
  [ADD] Likes pizza
  [ADD] Likes building automations

/new                                   # brand-new conversation, no chat history

you> Who am I?
  recalled: Name is Dave | Likes pizza | Likes building automations
bot> You're Dave. You enjoy pizza and building automations.

you> I had pizza yesterday but honestly I don't like it anymore. Pasta is my thing now.
  [DELETE] Likes pizza
  [ADD] Dislikes pizza
  [ADD] Likes pasta

/new

you> What should I cook tonight?
  recalled: Likes pasta | Dislikes pizza | Name is Dave | Likes building automations
bot> One-pot creamy tomato basil pasta...
```

Built from scratch (no Mem0 / LangChain dependency) as a study of how production memory layers
work — and with an **evaluation suite that measures** whether the memory stays correct.

## Features

- **Fact extraction** — turns conversations into short, durable facts; ignores small talk and
  claims the *assistant* made that the user never confirmed.
- **Self-correcting updates** — every new fact is compared with related memories and an LLM
  decides **ADD / UPDATE / DELETE**, so "moved to Galway" *replaces* "lives in Cork" instead of
  piling up contradictions.
- **Semantic recall** — relevant memories are retrieved with local embeddings and injected into
  the agent's system prompt each turn.
- **Audit log** — every change is recorded in SQLite (`old → new`), so memory is never a black box.
- **Multi-user** — memories are isolated per `user_id`.
- **Three interfaces** — terminal chat, Streamlit web UI with a live memory panel, and an
  **MCP server** so Claude Desktop / Cursor / any MCP client can use it as memory.
- **100% free to run** — Groq free tier (or Gemini / local Ollama), CPU embeddings, embedded Qdrant.
  No GPU, no Docker required.

## How it works

```mermaid
flowchart LR
    U[User message] --> R[Recall: embed + vector search]
    R --> C[Chat LLM reply<br/>memories in system prompt]
    C --> E[1. Extract facts<br/>LLM]
    E -->|no facts| X[done - 1 cheap call]
    E --> S[2. Find related memories<br/>search by each fact + raw message]
    S --> D[3. Decide<br/>LLM: ADD / UPDATE / DELETE]
    D --> A[4. Apply + validate]
    A --> Q[(Qdrant<br/>vectors)]
    A --> H[(SQLite<br/>history)]
    Q --> R
```

### Design decisions

| Problem | What Mnemo does |
|---|---|
| Contradictions survive ("likes pizza" + "doesn't like pizza") | Extraction is told to keep negations as facts; related memories are searched with **both** the facts and the raw user message, so the old memory is found even when the extractor phrases things oddly. Explicit contradiction rules + examples in the update prompt. |
| LLMs hallucinate / mangle UUIDs | The decision step sees existing memories as small integers `0..n`; Mnemo maps them back and **ignores** any id it didn't offer. |
| Duplicates pile up | Normalised duplicate check before every ADD; prompt prefers UPDATE over ADD on the same topic. |
| Wasted tokens on small talk | If extraction finds nothing, the update step is skipped (1 call instead of 2). |
| Malformed JSON from the model | JSON mode + tolerant parser (code fences, surrounding prose) + one retry. |
| Is any of this actually better? | `evals/` runs the pipeline against a **naive add-only baseline** on scripted scenarios, graded by an LLM judge plus exact checks. |

## Quick start

```bash
git clone https://github.com/Lauv24/mnemo && cd mnemo
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -e ".[all]"

cp .env.example .env              # then paste a free key from https://console.groq.com/keys
```

**Terminal chat**

```bash
mnemo --user dave
```

Commands: `/memories`, `/history`, `/forget <id>`, `/new` (new conversation, keep memory), `/reset`, `/quit`.

**Web UI** — chat on the left, live memory + change history on the right

```bash
streamlit run app/streamlit_app.py
```

**As a library**

```python
from mnemo import Memory

memory = Memory.from_settings()
memory.add("I'm Dave, I build automations and I'm allergic to peanuts.", user_id="dave")
memory.search("what snacks are safe?", user_id="dave")
# [MemoryRecord(text='Is allergic to peanuts', score=0.71, ...), ...]
```

**MCP server** — add to Claude Desktop's `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "mnemo": {
      "command": "C:/path/to/mnemo/.venv/Scripts/mnemo-mcp.exe",
      "env": {
        "MNEMO_LLM_API_KEY": "gsk_...",
        "MNEMO_QDRANT_PATH": "C:/path/to/mnemo/data/qdrant",
        "MNEMO_HISTORY_DB": "C:/path/to/mnemo/data/history.sqlite"
      }
    }
  }
}
```

Tools exposed: `remember`, `recall`, `list_memories`, `forget`.

> The embedded on-disk Qdrant can only be opened by one process at a time. To share memory
> between the web UI and the MCP server simultaneously, run `docker compose up -d` and set
> `MNEMO_QDRANT_URL=http://localhost:6333`.

## Evaluation

```bash
python evals/run_evals.py              # smart pipeline vs naive baseline
python evals/run_evals.py --strategy smart -k reversal
```

10 scenarios cover identity, preference reversals, relocations, job changes, refinements,
duplicates, multi-fact messages, small talk and assistant hallucinations. Results are written to
`evals/results/latest.json`.

### Results

`openai/gpt-oss-120b` via Groq, `bge-small-en-v1.5` embeddings, run on 2026-11-30:

| Strategy | Scenarios passed | Checks passed |
|---|---|---|
| **Mnemo (extract + update)** | **10 / 10** | **24 / 24** |
| Naive baseline (extract + append) | 4 / 10 | 18 / 24 |

Where the baseline breaks, and what Mnemo stored instead:

| Scenario | Naive baseline ends with | Mnemo ends with |
|---|---|---|
| preference_reversal | Likes pizza, No longer likes pizza, Likes pasta, ... | Likes pasta, Likes building automations |
| relocation | Lives in Cork, Lives in Galway, ... | Lives in Galway, ... |
| job_change | Works at Google as a data analyst, No longer works at Google, Works as ML engineer at Stripe, ... | Works as ML engineer at Stripe |
| dietary_flip | Is vegan, No longer vegan, Eats fish, Eats chicken | Eats fish, Eats chicken |
| no_duplicates | Is vegetarian, Is vegetarian, Does not eat meat | Is vegetarian |

LLM outputs vary between runs; the smart pipeline scored 10/10 on two consecutive runs. The judge
evaluates every memory independently, because retrieval can surface "Likes pizza" without the
"No longer likes pizza" that is meant to cancel it.

## Tests

```bash
pytest -q
```

Unit tests run fully offline (scripted fake LLM + hashing embedder + in-memory Qdrant) and cover
the contradiction path, id mapping, hallucinated ids, duplicates, user isolation and JSON retries.
CI runs them on every push.

## Project layout

```
mnemo/
  memory.py       # the pipeline: extract -> retrieve -> decide -> apply
  prompts.py      # extraction, update, chat and judge prompts
  store.py        # Qdrant vector store (embedded, in-memory or server)
  history.py      # SQLite audit log
  llm.py          # OpenAI-compatible client + robust JSON parsing
  embeddings.py   # local fastembed embeddings
  agent.py        # chat agent: recall -> reply -> learn
  cli.py          # terminal chat
  mcp_server.py   # MCP tools
app/streamlit_app.py
evals/            # scenarios + runner (LLM-judged)
tests/            # offline unit tests
```

## Configuration

All settings are environment variables (see [`.env.example`](.env.example)). Swap providers by
changing three lines — Groq, Gemini, OpenAI, OpenRouter and Ollama all work through the
OpenAI-compatible API.

## Deploying the web demo

The web app deploys to [Streamlit Community Cloud](https://share.streamlit.io) for free:

1. New app from this repo, main file `app/streamlit_app.py`, Python 3.12.
2. In the app's **Secrets**, add:
   ```toml
   MNEMO_LLM_API_KEY = "gsk_..."
   MNEMO_PUBLIC_DEMO = "true"
   ```

Public demo mode gives every visitor a private, random memory space (nobody sees anyone
else's memories), hides the user switcher, and caps messages per session to protect the free
API quota. Storage on Streamlit Cloud is temporary; set `MNEMO_QDRANT_URL` and
`MNEMO_QDRANT_API_KEY` to a free [Qdrant Cloud](https://cloud.qdrant.io) cluster to persist it.
Every push to `main` redeploys automatically.

## Acknowledgements

The two-phase extract/update approach is inspired by the
[Mem0 paper](https://arxiv.org/abs/2504.19413). Mnemo is an independent, from-scratch
implementation.

## License

MIT
