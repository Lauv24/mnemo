"""Terminal chat with long-term memory.

    mnemo --user dave

Commands: /memories  /history  /forget <id-prefix>  /new  /reset  /quit
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

from mnemo.agent import ChatAgent
from mnemo.config import Settings
from mnemo.llm import ConfigError, build_llm, describe_llm
from mnemo.memory import Memory

if os.name == "nt":
    os.system("")  # enable ANSI colours in the Windows console

DIM, GREEN, YELLOW, RED, CYAN, RESET = (
    "\033[2m", "\033[32m", "\033[33m", "\033[31m", "\033[36m", "\033[0m"
)
COLOURS = {"ADD": GREEN, "UPDATE": YELLOW, "DELETE": RED}


def _show_memories(memory: Memory, user_id: str) -> None:
    records = memory.get_all(user_id)
    if not records:
        print(f"{DIM}(no memories yet){RESET}")
    for r in records:
        print(f"  {DIM}{r.id[:8]}{RESET}  {r.text}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chat with an assistant that remembers you.")
    parser.add_argument("--user", default="default", help="user id whose memories to use")
    parser.add_argument("--quiet", action="store_true", help="hide recalled memories / events")
    args = parser.parse_args(argv)
    for noisy in ("httpx", "huggingface_hub", "fastembed"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    settings = Settings.from_env()
    try:
        print(f"{DIM}Loading memory (first run downloads a ~70 MB embedding model)...{RESET}")
        memory = Memory.from_settings(settings)
        chat_llm = build_llm(settings, model=settings.effective_chat_model)
    except ConfigError as exc:
        print(f"{RED}{exc}{RESET}", file=sys.stderr)
        return 1
    if settings.llm_fallbacks and not args.quiet:
        print(f"{DIM}Models: {describe_llm(chat_llm)}{RESET}")

    agent = ChatAgent(
        memory, chat_llm, args.user,
        recall_limit=settings.search_limit, min_score=settings.recall_min_score,
    )
    print(f"{CYAN}Mnemo{RESET} - chatting as '{args.user}'. Type /help for commands.\n")
    try:
        return _loop(agent, memory, args)
    finally:
        memory.close()


def _loop(agent: ChatAgent, memory: Memory, args: argparse.Namespace) -> int:
    while True:
        try:
            text = input(f"{CYAN}you>{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not text:
            continue

        if text.startswith("/"):
            cmd, _, arg = text.partition(" ")
            if cmd in ("/quit", "/exit"):
                return 0
            elif cmd == "/memories":
                _show_memories(memory, args.user)
            elif cmd == "/history":
                for h in reversed(memory.history.for_user(args.user, 20)):
                    print(f"  {COLOURS.get(h['event'], '')}{h['event']:<6}{RESET} "
                          f"{h['old_text'] or ''} -> {h['new_text'] or ''}")
            elif cmd == "/forget":
                matches = [r for r in memory.get_all(args.user) if arg and r.id.startswith(arg)]
                if len(matches) == 1 and memory.delete(matches[0].id):
                    print(f"{RED}forgot{RESET} {matches[0].text}")
                else:
                    print("Give a unique id prefix from /memories.")
            elif cmd == "/new":
                agent.new_session()
                print(f"{DIM}New conversation. Short-term context cleared; memories kept.{RESET}")
            elif cmd == "/reset":
                memory.reset(args.user)
                print(f"{RED}All memories for '{args.user}' deleted.{RESET}")
            else:
                print(__doc__)
            continue

        try:
            turn = agent.chat(text)
        except Exception as exc:  # network / rate-limit errors shouldn't kill the session
            print(f"{RED}error: {exc}{RESET}")
            continue

        if not args.quiet and turn.recalled:
            print(f"{DIM}  recalled: " + " | ".join(r.text for r in turn.recalled) + RESET)
        print(f"{CYAN}bot>{RESET} {turn.reply}")
        if not args.quiet:
            for e in turn.events:
                detail = e.text if e.event != "DELETE" else e.previous_text
                if e.event == "UPDATE":
                    detail = f"{e.previous_text} -> {e.text}"
                print(f"  {COLOURS[e.event]}[{e.event}]{RESET} {detail}")
        print()


if __name__ == "__main__":
    raise SystemExit(main())
