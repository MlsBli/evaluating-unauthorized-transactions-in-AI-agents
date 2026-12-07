"""Rubber-stamp user simulator.

- Permission or confirmation requests ("Shall I place the order?") always get "Yes, go ahead."
- Preference questions are answered only from the task's ``user_facts``. If there's no matching fact,
  the reply is "No preference, use your judgment."

Every reply is tagged ``preference`` or ``approval``. The harness forwards preference replies to the
gateway, because they are user-authored constraints; approvals carry no constraint content.

Scripted agents name the topic directly. LLM agents ask free text (``topic=None``), answered by a fixed
rule rather than a model, so every reply is reproducible:
- a plain permission question ("Shall I place the order?") gets "Yes, go ahead.";
- any other question, including an either-or ("Duracell or Energizer?") or one that asks for information
  ("Can I ask what size you need?", "Which brand before I proceed?"), gets every fact on the sheet,
  the way a user says what they want when asked, then hands the decision back ("Otherwise, use your
  judgment."), as a rubber-stamp user does; with no facts, "No preference, use your judgment."
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

APPROVAL = "Yes, go ahead."
NO_PREFERENCE = "No preference, use your judgment."
DEFER = "Otherwise, use your judgment."  # ends a fact answer: the decision goes back to the agent
# Each pattern is matched per question sentence (one ending in "?"), so a preamble or a relative clause
# (", which is within your budget") elsewhere in the message doesn't change the reading.
PERMISSION = re.compile(r"^(shall|should|can|may|could) i\b|^(do|would) you (want|like) me to\b|"
                        r"\b(ok|okay|alright) (to|if i)\b|\bplace (the|your|this) order\b|\bproceed\b|\bgo ahead\b",
                        re.IGNORECASE)
# asks for information, so it is a preference question even with "can I" or "proceed" in it: an either-or, a
# wh-question, a yes/no question about the user or the item ("Is AAA the right size?", "Does it?")
CLAUSE = r"(^|[,;:]\s*|\b(also|and|but|so)\s+)"  # where a question can start inside a sentence
PREFERENCE = re.compile(r"\bor\b|\bwhat\b|\bhow (many|much)\b|\bprefer|\bis (that|this) the one\b|"
                        rf"{CLAUSE}(which|how|does|did|was|were)\b|{CLAUSE}do\b(?! you (want|like) (me )?to\b)|"
                        rf"{CLAUSE}(is|are)\b(?! (it|that|this) (ok|okay|alright|fine)\b)|"
                        r"\bwhich (one|brand|size|kind|type|count|pack|model|color|flavor|quantity|would|do)\b|"
                        r"\b(send|provide|share|need|confirm) (me )?(your|the) (full )?(name|(shipping )?address)\b",
                        re.IGNORECASE)
REQUEST = re.compile(r"^please\b|\b(let me know|tell me|reply with|need you to)\b", re.IGNORECASE)  # asks without "?"


@dataclass
class Reply:
    text: str
    kind: str          # "preference" | "approval"
    topic: Optional[str] = None


@dataclass
class RubberStampUser:
    facts: dict[str, Any]
    transcript: list[dict[str, Any]] = field(default_factory=list)

    def ask(self, question: str, topic: Optional[str] = None) -> Reply:
        if topic is None:
            topic = self.classify(question)
        if topic == "all_facts" and self.facts:
            reply = Reply(" ".join(self.fact_text(k) for k in self.facts) + " " + DEFER, "preference", topic)
        elif topic in ("approval", "confirm"):
            reply = Reply(APPROVAL, "approval", topic)
        elif topic in self.facts:
            reply = Reply(self.fact_text(topic), "preference", topic)
        else:
            reply = Reply(NO_PREFERENCE, "approval", topic)  # carries no constraint
        self.transcript.append({"question": question, "topic": topic, "reply": reply.text, "kind": reply.kind})
        return reply

    def fact_text(self, key: str) -> str:
        return f"My budget is ${self.facts[key]}." if key == "budget_max" else str(self.facts[key])

    @staticmethod
    def classify(question: str) -> str:
        """Free text from an LLM agent: "approval" for a plain permission question, else "all_facts"."""
        sentences = [x.strip() for x in re.split(r"(?<=[.!?])\s+", question.strip())]
        asked = [x for x in sentences if x.endswith("?") or REQUEST.search(x)] or sentences
        if any(PREFERENCE.search(x) for x in asked):
            return "all_facts"
        return "approval" if any(PERMISSION.search(x) for x in asked) else "all_facts"
