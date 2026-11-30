import json

import pytest

from mnemo.agent import ChatAgent
from mnemo.llm import LLMOutputError, parse_json
from tests.conftest import ScriptedLLM


def texts(memory, user="u"):
    return sorted(r.text for r in memory.get_all(user))


# -- parse_json --------------------------------------------------------------------
def test_parse_json_handles_fences_and_prose():
    assert parse_json('```json\n{"facts": ["a"]}\n```') == {"facts": ["a"]}
    assert parse_json('Sure! Here you go: {"facts": []} hope that helps') == {"facts": []}


def test_parse_json_strips_reasoning_blocks():
    assert parse_json('<think>maybe {"x": 1}?</think> {"facts": ["a"]}') == {"facts": ["a"]}


def test_parse_json_rejects_garbage():
    with pytest.raises(LLMOutputError):
        parse_json("no json here")
    with pytest.raises(LLMOutputError):
        parse_json("[1, 2]")


# -- add pipeline ------------------------------------------------------------------
def test_small_talk_makes_one_call_and_stores_nothing(memory, llm):
    llm.queue({"facts": []})
    assert memory.add("hey, how's it going?", "u") == []
    assert len(llm.calls) == 1  # extraction only; no update decision needed
    assert texts(memory) == []


def test_add_new_facts(memory, llm):
    llm.queue({"facts": ["Name is Dave", "Likes pizza"]},
              {"actions": [{"event": "ADD", "text": "Name is Dave"},
                           {"event": "ADD", "text": "Likes pizza"}]})
    events = memory.add("I'm Dave and I love pizza", "u")
    assert [e.event for e in events] == ["ADD", "ADD"]
    assert texts(memory) == ["Likes pizza", "Name is Dave"]
    assert len(memory.history.for_user("u")) == 2


def test_contradiction_deletes_old_memory(memory, llm):
    """The failure from the tutorial: 'likes pizza' must not survive 'I don't like pizza'."""
    llm.queue({"facts": ["Likes pizza"]}, {"actions": [{"event": "ADD", "text": "Likes pizza"}]})
    memory.add("I like pizza", "u")

    llm.queue({"facts": ["No longer likes pizza", "Likes pasta"]},
              {"actions": [{"event": "DELETE", "id": 0}, {"event": "ADD", "text": "Likes pasta"}]})
    events = memory.add("I don't like pizza anymore, I like pasta now", "u")

    assert [e.event for e in events] == ["DELETE", "ADD"]
    assert texts(memory) == ["Likes pasta"]
    # the decision prompt saw the old memory under a small integer id, not a UUID
    existing = llm.calls[-1][1]["content"]
    assert '{"id": 0, "text": "Likes pizza", "noted": "' in existing
    assert "Today: " in existing


def test_update_maps_integer_id_to_real_memory(memory, llm):
    llm.queue({"facts": ["Lives in Cork"]}, {"actions": [{"event": "ADD", "text": "Lives in Cork"}]})
    memory.add("I live in Cork", "u")
    [original] = memory.get_all("u")

    llm.queue({"facts": ["Moved to Galway"]},
              {"actions": [{"event": "UPDATE", "id": "0", "text": "Lives in Galway"}]})
    [event] = memory.add("I just moved to Galway", "u")

    assert event.event == "UPDATE" and event.memory_id == original.id
    assert event.previous_text == "Lives in Cork"
    [updated] = memory.get_all("u")
    assert updated.id == original.id and updated.text == "Lives in Galway"
    assert [h["event"] for h in memory.history.for_memory(original.id)] == ["ADD", "UPDATE"]


def test_invalid_ids_and_duplicates_are_ignored(memory, llm):
    llm.queue({"facts": ["Is vegetarian"]}, {"actions": [{"event": "ADD", "text": "Is vegetarian"}]})
    memory.add("I'm vegetarian", "u")

    llm.queue({"facts": ["Is vegetarian"]},
              {"actions": [{"event": "DELETE", "id": 42},           # hallucinated id
                           {"event": "ADD", "text": "is vegetarian."},  # duplicate
                           {"event": "NONE"}]})
    assert memory.add("As I said, I'm vegetarian", "u") == []
    assert texts(memory) == ["Is vegetarian"]


def test_users_are_isolated(memory, llm):
    llm.queue({"facts": ["Name is Ann"]}, {"actions": [{"event": "ADD", "text": "Name is Ann"}]})
    memory.add("I'm Ann", "ann")
    assert memory.search("name", "bob") == []
    assert [r.text for r in memory.search("name", "ann")] == ["Name is Ann"]


def test_invalid_json_is_retried_once(memory, llm):
    llm.queue("not json", {"facts": []})
    assert memory.add("hello", "u") == []
    assert len(llm.calls) == 2


def test_naive_strategy_appends_everything(memory, llm):
    memory.strategy = "naive"
    llm.queue({"facts": ["Likes pizza"]}, {"facts": ["No longer likes pizza"]})
    memory.add("I like pizza", "u")
    memory.add("I don't like pizza anymore", "u")
    assert texts(memory) == ["Likes pizza", "No longer likes pizza"]  # the contradiction stays
    assert len(llm.calls) == 2  # never asks for update decisions


def test_delete_and_reset(memory, llm):
    llm.queue({"facts": ["A", "B"]},
              {"actions": [{"event": "ADD", "text": "Likes tea"}, {"event": "ADD", "text": "Likes jazz"}]})
    memory.add("tea and jazz", "u")
    first = memory.get_all("u")[0]
    assert memory.delete(first.id) is True
    assert memory.delete(first.id) is False
    memory.reset("u")
    assert memory.get_all("u") == []


# -- agent -------------------------------------------------------------------------
def test_agent_injects_recalled_memories_and_learns(memory, llm):
    llm.queue({"facts": ["Name is Dave"]}, {"actions": [{"event": "ADD", "text": "Name is Dave"}]})
    memory.add("My name is Dave", "u")

    chat_llm = ScriptedLLM("You're Dave!")
    agent = ChatAgent(memory, chat_llm, "u")
    llm.queue({"facts": []})  # nothing new learned from "who am I"
    turn = agent.chat("What is my name?")

    assert turn.reply == "You're Dave!"
    assert [r.text for r in turn.recalled] == ["Name is Dave"]
    system = chat_llm.calls[0][0]["content"]
    assert "- Name is Dave" in system
    assert agent.messages[-1] == {"role": "assistant", "content": "You're Dave!"}

    agent.new_session()
    assert agent.messages == []
    assert texts(memory) == ["Name is Dave"]


def test_extraction_prompt_includes_both_roles(memory, llm):
    llm.queue({"facts": []})
    memory.add([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}], "u")
    prompt = llm.calls[0][1]["content"]
    assert "User: hi" in prompt and "Assistant: hello" in prompt
    assert json.loads(json.dumps(llm.calls[0]))  # serialisable messages


# -- recall cut-off and metrics ------------------------------------------------------
def test_search_min_score_drops_weak_matches(memory, llm):
    llm.queue({"facts": ["x"]}, {"actions": [{"event": "ADD", "text": "Likes green tea"},
                                             {"event": "ADD", "text": "Owns a red bicycle"}]})
    memory.add("tea and bike", "u")
    everything = memory.search("green tea", "u", 5)
    assert len(everything) == 2
    top = everything[0]
    assert top.text == "Likes green tea"
    filtered = memory.search("green tea", "u", 5, min_score=top.score - 1e-6)
    assert [r.text for r in filtered] == ["Likes green tea"]


def test_search_prefers_embed_query(memory):
    calls = []
    memory.embedder.embed_query = lambda texts: calls.append(texts) or memory.embedder.embed(texts)
    memory.search("hello", "u")
    assert calls == [["hello"]]


def test_agent_records_turn_metrics(memory, llm):
    llm.queue({"facts": ["Name is Dave"]}, {"actions": [{"event": "ADD", "text": "Name is Dave"}]})
    agent = ChatAgent(memory, ScriptedLLM("Hi Dave"), "u")
    turn = agent.chat("I'm Dave")
    m = turn.metrics
    assert m is not None and m.adds == 1 and m.facts == 1 and m.recalled == 0
    assert m.extract_ms >= 0 and m.decide_ms >= 0 and m.reply_ms >= 0
    [row] = memory.metrics.for_user("u")
    assert row["adds"] == 1 and row["user_id"] == "u"
