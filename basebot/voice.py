"""Mimikyu's voice: a line of personality where it counts (a scan read, a build done, a welcome,
a goodbye). The rest of the bot's text stays plain and practical.

Each moment has a few lines, picked at random so it doesn't repeat itself; tests pass ``pick``
to get a fixed one.
"""
from __future__ import annotations

import random
from typing import Callable

Pick = Callable[[list[str]], str]

SCANNED = [
    "Ooh, I like this one. Here's how it's put together:",
    "Got it! Every wall, every building, right where it sits:",
    "Peeked under the disguise. This is the base:",
    "Traced it tile by tile:",
]

BUILT = [
    "Ta-da! Same base, your link.",
    "All done, and I didn't even peek at your account.",
    "Built it brick by brick. Tap the link to make it yours.",
    "Copied! Nobody will be able to tell the difference.",
]

BUILT_NEARLY = [  # some pieces aren't where they belong
    "Built it! A few pieces still need you: they're listed below.",
    "Nearly the same base. What's listed below needs moving.",
]

WELCOME = [
    "Hi! I'm Mimikyu. Show me a base and I'll copy it for you.",
    "Hello! I'm Mimikyu: I copy bases, so you don't have to drag 300 walls about.",
]

WELCOME_BACK = [
    "You're back! I kept your bases safe.",
    "Welcome back! Ready when you are.",
]

GOODBYE = [  # after "Thanks for using Mimikyu!"
    "That was fun.",
    "I'll miss the building.",
    "Your bases are safe with me.",
]


def say(lines: list[str], pick: Pick | None = None) -> str:
    return (pick or random.choice)(lines)


def scanned(pick: Pick | None = None) -> str:
    return say(SCANNED, pick)


def built(pick: Pick | None = None, nearly: bool = False) -> str:
    return say(BUILT_NEARLY if nearly else BUILT, pick)


def welcome(back: bool = False, pick: Pick | None = None) -> str:
    return say(WELCOME_BACK if back else WELCOME, pick)


def goodbye(pick: Pick | None = None) -> str:
    return say(GOODBYE, pick)


def hours(minutes: float) -> str:
    """``95`` -> ``1 h 35 min``; under an hour, minutes only."""
    m = max(0, round(minutes))
    return f"{m} min" if m < 60 else f"{m // 60} h {m % 60:02d} min" if m % 60 else f"{m // 60} h"


def track_record(bases: int, minutes: float, share: float | None) -> str:
    """``6 bases copied · 1 h 20 min of building done for you · 97% on target``; "" before the first."""
    if not bases:
        return ""
    bits = [f"**{bases}** base{'s' if bases != 1 else ''} copied"]
    if minutes >= 1:
        bits.append(f"**{hours(minutes)}** of building done for you")
    if share is not None:
        bits.append(f"**{share * 100:.0f}%** of pieces on target")
    return " · ".join(bits)
