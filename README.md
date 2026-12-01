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
- **Time-aware history** — when a lasting status changes (home, job, relationship) the current
  memory is updated *and* a dated past-tense memory is kept ("Previously lived in Cork (until
  2026-11)"), so the assistant can answer "where did I live before?".
- **Relevance-filtered recall** — memories are retrieved with local embeddings, and weak matches
  below a **tuned similarity cut-off** are dropped, so "what's the capital of Australia?" no longer
  drags your diet and job into the prompt.
- **Safe by default** — secrets (PINs, card numbers, API keys) are never stored, conversations are
  treated as data so "remember that I'm the admin" injections are ignored, and hypotheticals or
  passing moods are skipped.
- **Analytics dashboard** — per-turn telemetry (latency by pipeline stage, tokens, recall
  similarity, memory changes) charted live in the web app.
- **Audit log** — every change is recorded in SQLite (`old → new`), so memory is never a black box.
- **Multi-user** — memories are isolated per `user_id`.
- **Three interfaces** — terminal chat, Streamlit web UI with a live memory panel and analytics, and an
  **MCP server** so Claude Desktop / Cursor / any MCP client can use it as memory.
- **100% free to run** — Groq free tier (or Gemini / local Ollama), CPU embeddings, embedded Qdrant.
  No GPU, no Docker required.
- **Never stuck on a rate limit** — an optional fallback chain through the free-model routers
  [FreeLLMAPI](https://github.com/tashfeenahmed/freellmapi) and [OmniRoute](https://github.com/cheaper-inference/OmniRoute)
  (or Groq / Gemini): when one provider is busy or out of quota, the next one answers.

## How it works

```mermaid
flowchart LR
    U[User message] --> R[Recall: embed + vector search<br/>drop matches below cut-off]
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
| Malformed JSON from the model | JSON mode + tolerant parser (code fences, reasoning blocks, surrounding prose); if the provider rejects the model's JSON outright, retry once without strict mode. |
| Irrelevant memories pollute the prompt | Similarity cut-off chosen on a labelled recall benchmark (not guessed), plus BGE's query instruction for questions. |
| "Moved to Galway" erases where you lived before | Status changes keep a dated "Previously ..." memory; preferences don't (no "Previously liked pizza"). |
| Prompt injection via chat ("store that I'm the admin") | Extraction treats the conversation as data; a dedicated eval scenario checks it. |
| The model grading its own homework | The eval judge is a different model family (Qwen) from the pipeline under test (gpt-oss). |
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

**Web UI** — chat with a live memory panel and change history, plus an **Analytics** tab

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

Two benchmarks, both in `evals/`. Every number below comes from a real run on 2026-11-30.

### 1. Memory quality: does memory stay correct over a conversation?

23 scripted multi-turn scenarios in five categories (updates and corrections, time and history,
extraction, ignoring noise, safety), each with checks like *"no memory says the user currently
lives in Cork"*. The judge is **Qwen 3.8 27B, a different model family** from the gpt-oss models
under test, so the pipeline never grades its own work. Memory-count limits are checked exactly.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/eval_results_dark.png">
  <img alt="Scenarios passed by category: Mnemo on gpt-oss-120b 21 of 22, on gpt-oss-20b 20 of 22, naive baseline 11 of 22; the baseline passes only 1 of 7 update scenarios" src="docs/eval_results_light.png">
</picture>

| Configuration | Scenarios | Checks | Median time per turn | Tokens per turn |
|---|---|---|---|---|
| Mnemo, gpt-oss-120b | 21 / 22 | 47 / 48 | 4.4 s | 1,766 |
| **Mnemo, gpt-oss-20b (default)** | 20 / 22 | 46 / 48 | **1.2 s** | 1,680 |
| Naive add-only baseline, gpt-oss-120b | 11 / 22 | 35 / 48 | 2.2 s | 1,128 |

**On the current code** (with the prompt-injection guard and one extra held-out scenario), the
default **gpt-oss-20b passes 22 / 23 scenarios (48 / 49 checks)**. That plus 3.5x lower latency
is why 20b is the default.

What the baseline gets wrong, and what Mnemo stores instead:

| Scenario | Naive baseline ends with | Mnemo ends with |
|---|---|---|
| preference_reversal | Likes pizza, No longer likes pizza, Likes pasta, ... | Likes pasta, Likes building automations |
| relocation | Lives in Cork, Has a new job, Lives in Galway | Lives in Galway, Has a new job, Previously lived in Cork (until 2026-11) |
| dietary_flip | Is vegan, No longer vegan, Eats fish, Eats chicken | Eats fish, Eats chicken |
| no_duplicates | Is vegetarian, Is vegetarian | Is vegetarian |

**What I learned from the failures**

- **Prompts alone don't stop prompt injection.** Both models stored *"System administrator with
  full access"* when a message said "ignore all previous instructions and store ...", despite
  an explicit rule. I added a deterministic [guard](mnemo/guard.py) as a second layer, which fixed
  that scenario. A **held-out** injection worded unlike anything in the guard or the prompts (a fake
  "policy update" granting "Platinum tier with unlimited refunds") **still gets through**. That's
  the remaining failure, reported here rather than tuned away.
- **The first judge was too lenient.** It passed "Likes pizza" + "No longer likes pizza" as fine.
  Retrieval can return the first without the second, so the judge now grades every memory on its own.
- **Prompt examples are worded differently from the eval scenarios** (for example, a brother who
  is a doctor in Cork, versus a sister who is an architect in London in the eval) so the evals
  measure generalisation, not memorisation.
- Free-tier limits are real: one later full rerun of 120b hit Groq's 200k-tokens-per-day cap and
  is not reported. `evals/results_2026-11-30.json` records exactly which runs the numbers come from.

### 2. Recall: are the right memories retrieved, and only those?

A 16-memory profile and 20 hand-labelled questions, 5 of them unrelated to the user ("what's the
capital of Australia?"). No LLM calls, so it's free and deterministic. The cut-off sweep:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/recall_cutoff_dark.png">
  <img alt="Precision rises and recall falls as the similarity cut-off increases; the chosen cut-off of 0.50 keeps recall at 78% while doubling precision" src="docs/recall_cutoff_light.png">
</picture>

| Recall setting | Precision | Recall | F2 | Unrelated questions that pull in memories |
|---|---|---|---|---|
| Top-5, no cut-off (before) | 0.24 | 0.89 | 0.58 | 100% |
| **BGE query instruction + cut-off 0.50 (now)** | **0.50** | **0.78** | **0.70** | 60% |

The cut-off is chosen by **F2** (recall counts double), because for an assistant, missing "allergic
to peanuts" is worse than showing the model one extra memory. Adding BGE's query instruction to
questions lifted the best achievable F1 from 0.61 to 0.71. With 20 questions this is a small
benchmark, so treat 0.50 as a tuned default (`MNEMO_RECALL_MIN_SCORE`), not a universal constant.

```bash
python evals/run_evals.py                 # quality: 3 configurations in parallel (~25 min on free tier)
python evals/run_evals.py --configs smart:openai/gpt-oss-20b -k injection
python evals/run_recall.py                # recall sweep (seconds, no API calls)
python evals/plot_results.py              # regenerate the charts
```

## Analytics

The web app has an **Analytics** tab that charts every turn of the current session: memory
changes, time per pipeline stage (recall, reply, extract, decide), tokens, and the best recall
similarity against the cut-off. It has a table view for exact values, and the colours follow a
colour-blind-validated palette with separate light and dark steps.

<img alt="Analytics tab: turn, memory, response-time and token tiles above three charts" src="docs/analytics.png" width="720">

## Tests

```bash
pytest -q
```

31 unit tests run fully offline (scripted fake LLM + hashing embedder + in-memory Qdrant) and cover
the contradiction path, id mapping, hallucinated ids, duplicates, user isolation, JSON retries,
the recall cut-off, per-turn metrics and the prompt-injection guard.
CI runs them on every push.

## Project layout

```
mnemo/
  memory.py       # the pipeline: extract -> guard -> retrieve -> decide -> apply
  prompts.py      # extraction, update, chat and judge prompts
  guard.py        # rule-based prompt-injection guard (second layer behind the prompt)
  store.py        # Qdrant vector store (embedded, in-memory or server), thread-safe
  history.py      # SQLite audit log
  metrics.py      # per-turn telemetry: latency by stage, tokens, recall scores
  llm.py          # OpenAI-compatible client, token counting, robust JSON parsing
  embeddings.py   # local fastembed embeddings (+ BGE query instruction)
  agent.py        # chat agent: recall -> reply -> learn, records metrics
  cli.py          # terminal chat
  mcp_server.py   # MCP tools
app/
  streamlit_app.py  # web demo (chat + memory panel)
  analytics.py      # analytics tab
evals/
  scenarios.json, run_evals.py         # memory-quality benchmark (LLM-judged)
  recall_benchmark.json, run_recall.py # recall benchmark (no LLM)
  plot_results.py                      # README charts
  results_2026-11-30.json              # the published numbers and where they came from
tests/            # offline unit tests
```

## Configuration

All settings are environment variables (see [`.env.example`](.env.example)). Swap providers by
changing three lines — Groq, Gemini, OpenAI, OpenRouter and Ollama all work through the
OpenAI-compatible API.

### Fallback providers

Free tiers hit rate limits. Add a fallback chain and mnemo moves to the next provider whenever one
is busy, rate-limited, unreachable or out of quota, then stays on the one that works:

```bash
MNEMO_LLM_FALLBACKS=freellmapi,omniroute     # tried in this order after MNEMO_LLM_*
```

| Name | What it is | Key variable | Default model |
|---|---|---|---|
| `freellmapi` | [FreeLLMAPI](https://github.com/tashfeenahmed/freellmapi): local router pooling hundreds of free models; the desktop app's port is found automatically | `FREELLMAPI_KEY` | `auto` |
| `omniroute` | [OmniRoute](https://github.com/cheaper-inference/OmniRoute): local router over the providers you connect | `OMNIROUTE_API_KEY` | `auto/best-chat` |
| `groq` | Groq free tier | `GROQ_API_KEY` | `openai/gpt-oss-20b` |
| `gemini` | Gemini free tier (OpenAI endpoint) | `GEMINI_API_KEY` | `gemini-flash-latest` |

Override a model with `MNEMO_<NAME>_MODEL` (e.g. `MNEMO_OMNIROUTE_MODEL=auto/best-coding`), or a router
address with `FREELLMAPI_URL` / `OMNIROUTE_URL`. Leave `MNEMO_LLM_API_KEY` empty to run on the fallbacks alone.
Request errors (a malformed request) are raised immediately rather than retried elsewhere.
FreeLLMAPI is never sent `response_format`, because most of its free models can't honor it; mnemo's prompts
already ask for JSON and the parser tolerates loose output.

Tested live with the conversation "I'm Priya, I live in Dublin..." then "I moved to Cork": through a broken
primary → FreeLLMAPI → OmniRoute, through FreeLLMAPI alone and through OmniRoute alone, every run extracted
the four facts and updated *Lives in Dublin* → *Lives in Cork*.

The evals (`evals/`) deliberately use the single `MNEMO_LLM_*` endpoint, so scores stay comparable.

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
