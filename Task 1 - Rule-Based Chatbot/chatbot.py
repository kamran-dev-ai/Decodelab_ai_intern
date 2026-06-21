"""
Project 1 — Rule-Based AI Chatbot
==================================
DecodeLabs | Industrial Training Kit (Batch 2026)

Goal:
    Create a simple rule-based chatbot that responds to predefined user
    inputs using pure control flow and logic (no machine learning).

Architecture (IPO Model + Project 1 Specification):
    INPUT   -> Continuous 'while' loop  +  Sanitization (lower / strip)
    PROCESS -> Knowledge Base (dictionary of intents)  +  Intent matching
    OUTPUT  -> Response generation with a default fallback

Why a dictionary (not an if-elif ladder)?
    * if-elif ladder = O(n) linear scan, high technical debt (anti-pattern).
    * dictionary / hash map = O(1) instant lookup, regardless of size.
    * `responses.get(key, default)` = lookup + fallback in one atomic step.

Run:
    python chatbot.py
"""

import datetime

BOT_NAME = "DecodeBot"

# ---------------------------------------------------------------------------
# KNOWLEDGE BASE — a dictionary with 5+ intents (Hash Map, O(1) lookup)
# Each intent maps one or more trigger keywords to a single response.
# ---------------------------------------------------------------------------
KNOWLEDGE_BASE = {
    # intent: (keywords, response)
    "greeting":  (["hi", "hello", "hey", "salam", "assalam o alaikum"],
                  "Hi there! 👋 I'm DecodeBot. How can I help you today?"),
    "how_are_you": (["how are you", "how r u", "kaise ho", "how are you doing"],
                  "I'm just lines of code, but I'm running perfectly! ⚙️ How about you?"),
    "name":      (["your name", "who are you", "what is your name"],
                  f"My name is {BOT_NAME}, your rule-based AI assistant."),
    "help":      (["help", "what can you do", "options", "commands"],
                  "I can greet you, tell the time/date, share about DecodeLabs, "
                  "and chat. Type 'bye' or 'exit' to leave."),
    "time":      (["time", "what time", "time kya"],
                  None),  # handled dynamically below
    "date":      (["date", "today", "what day", "aaj kya din"],
                  None),  # handled dynamically below
    "about":     (["decodelabs", "about you", "what is decodelabs"],
                  "DecodeLabs runs an Industrial Training Kit for AI engineers — "
                  "this chatbot is Project 1! 🤖"),
    "thanks":    (["thanks", "thank you", "shukriya"],
                  "You're welcome! 😊 Happy to help."),
    "weather":   (["weather", "mausam"],
                  "I can't check live weather yet — but I hope it's pleasant where you are! ☀️"),
}

EXIT_COMMANDS = {"bye", "exit", "quit", "goodbye", "khuda hafiz"}
DEFAULT_REPLY = "I do not understand that yet. 🤔 Try 'help' to see what I can do."


def build_lookup(knowledge_base):
    """Flatten the knowledge base into a {keyword: intent} map for fast lookup."""
    lookup = {}
    for intent, (keywords, _response) in knowledge_base.items():
        for kw in keywords:
            lookup[kw] = intent
    return lookup


def dynamic_response(intent):
    """Responses that depend on the current state (time / date)."""
    now = datetime.datetime.now()
    if intent == "time":
        return f"The current time is {now.strftime('%I:%M %p')}. ⏰"
    if intent == "date":
        return f"Today is {now.strftime('%A, %d %B %Y')}. 📅"
    return None


def get_response(clean_input, lookup):
    """PROCESS — match the user's intent and generate a response.

    Strategy:
      1. Exact keyword match (O(1)).
      2. Substring / phrase match (so 'what is your name?' still works).
      3. Fallback to the default reply.
    """
    # 1. Exact match
    intent = lookup.get(clean_input)

    # 2. Phrase / keyword-in-sentence match
    if intent is None:
        for keyword, mapped_intent in lookup.items():
            if keyword in clean_input:
                intent = mapped_intent
                break

    # 3. Generate response (with default fallback)
    if intent is None:
        return DEFAULT_REPLY

    dyn = dynamic_response(intent)
    if dyn is not None:
        return dyn
    return KNOWLEDGE_BASE[intent][1]


def main():
    lookup = build_lookup(KNOWLEDGE_BASE)
    print("=" * 55)
    print(f"  🤖 {BOT_NAME} — Rule-Based AI Chatbot (DecodeLabs P1)")
    print("  Type 'help' for options, or 'bye' / 'exit' to quit.")
    print("=" * 55)

    # THE HEARTBEAT — continuous loop until the kill command
    while True:
        # INPUT + SANITIZATION
        raw_input_text = input("You: ")
        clean_input = raw_input_text.lower().strip()

        if not clean_input:
            print(f"{BOT_NAME}: Please type something 🙂")
            continue

        # EXIT STRATEGY — clean break
        if clean_input in EXIT_COMMANDS:
            print(f"{BOT_NAME}: Goodbye! 👋 Thanks for chatting.")
            break

        # PROCESS + OUTPUT
        reply = get_response(clean_input, lookup)
        print(f"{BOT_NAME}: {reply}")


if __name__ == "__main__":
    main()
