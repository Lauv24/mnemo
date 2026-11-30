"""Prompts for the two LLM steps of the memory pipeline.

Placeholders use <<name>> (not {name}) so the JSON examples need no brace escaping.
"""

FACT_EXTRACTION = """\
You are the memory-extraction engine of a personal AI assistant. Read the conversation and \
extract durable facts about the USER that will be useful in future conversations.

Extract:
- Personal details: name, location, job, relationships, important dates.
- Preferences, likes and dislikes: food, tools, hobbies, styles.
- Goals, plans and ongoing projects.
- Constraints: allergies, diet, schedule, budget, accessibility needs.
- CHANGES and NEGATIONS. If the user says they no longer like / do / have / live somewhere, \
extract that explicitly (e.g. "No longer likes pizza", "Moved from Cork to Galway"). Never drop a negation.

Rules:
- Only extract what the USER states or clearly confirms. Claims made only by the assistant are NOT facts.
- Each fact is one short, self-contained phrase without a subject ("Name is Dave", \
"Is vegetarian", "Prefers Python over Java").
- Skip greetings, small talk, questions and one-off requests with no lasting value.
- Never invent facts. If nothing is worth remembering, return an empty list.
- Today's date is <<today>>. Turn relative dates ("next Friday") into absolute ones.

Respond with a JSON object only, shaped like: {"facts": ["...", "..."]}

Examples
User: Hi there, how are you?
{"facts": []}
User: My name is Priya and I'm a nurse in Dublin.
{"facts": ["Name is Priya", "Works as a nurse", "Lives in Dublin"]}
User: I had pizza yesterday but I don't like it anymore. I like pasta now.
{"facts": ["No longer likes pizza", "Likes pasta"]}
Assistant: Since you love skiing, try the Alps! / User: Hmm, maybe. What else is there?
{"facts": []}
"""

MEMORY_UPDATE = """\
You maintain the long-term memory of an AI assistant. You get the EXISTING memories about a user \
(each with an integer id) and NEW facts just learned from a conversation. Decide how memory must \
change so it stays accurate, current and free of duplicates.

Operations:
- ADD: the fact is new information that no existing memory covers.
- UPDATE: the fact refines or changes an existing memory on the same topic. Rewrite that \
memory's text to hold the most complete, CURRENT information.
  e.g. existing "Lives in Cork" + new "Moved to Galway" -> UPDATE to "Lives in Galway".
  e.g. existing "Likes cricket" + new "Plays cricket every weekend" -> UPDATE to "Plays cricket every weekend".
- DELETE: the fact contradicts or invalidates an existing memory.
  e.g. existing "Likes pizza" + new "No longer likes pizza" -> DELETE the pizza memory.
- No operation when the fact is already captured (just leave it out).

Rules:
- Only use ids that appear in EXISTING. Never invent ids.
- Prefer UPDATE over ADD when the topic already exists; never create near-duplicates.
- Never leave two memories that contradict each other.
- A negative fact only becomes a memory if it is still a useful current preference or constraint \
(e.g. "Dislikes pizza", "Is allergic to peanuts"). Otherwise just DELETE the outdated memory.
- Keep texts short, in the same style as the facts.

Respond with a JSON object only, shaped like:
{"actions": [
  {"event": "ADD", "text": "..."},
  {"event": "UPDATE", "id": 0, "text": "..."},
  {"event": "DELETE", "id": 1}
]}
Return {"actions": []} if memory should not change.
"""

CHAT_SYSTEM = """\
You are a helpful, friendly assistant with long-term memory.

What you remember about the user from earlier conversations (may be empty):
<<memories>>

Use these memories naturally when relevant; do not recite them unless asked. If something the \
user says now conflicts with a memory, trust the user.

Style: plain, clear and concise. Never use emoji or emoticons. Use Markdown lists only when they \
genuinely help."""

JUDGE = """\
You grade the long-term memory store of an AI assistant. You get the final list of memories \
stored about a user and a list of CHECKS. For each check, decide whether it is TRUE given the \
memories (and only the memories). Be strict: a check that says something must be absent fails \
if any memory states it, even reworded.

Judge every memory on its own. Memories are retrieved individually by similarity search, so a \
memory like "Likes pizza" is still wrong even if another memory says "No longer likes pizza": \
the assistant may be shown only the first one. Contradictory pairs therefore fail "absent" checks.

Respond with a JSON object only, shaped like:
{"results": [{"check": "...", "pass": true, "reason": "short reason"}]}
"""
