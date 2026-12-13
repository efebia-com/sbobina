# Segments out of a punctuated text and the times of its words, which come without the
# punctuation: what Qwen3-ASR and its aligner give.
#
# A segment ends where a sentence does, or before a pause, and lasts longer than nothing. The
# text is not changed: the segments joined are the text, its runs of spaces made one.

import re
from collections.abc import Callable
from dataclasses import dataclass


# The marks that end a sentence in Chinese (the ideographic full stop, the full-width question
# and exclamation marks), and the quotes and brackets that may follow them there.
_CJK_END = "\u3002\uff1f\uff01"
_CJK_CLOSERS = "\u201d\u300d\u300f\uff09"
# A word as it stands in the text. Chinese writes no space after a full stop, so its own
# sentence marks end a word too; not inside a Latin run, which the aligner times as one word.
_WORDS = re.compile(rf"\S+?[{_CJK_END}]+[{_CJK_CLOSERS}]*(?![A-Za-z0-9{_CJK_END}{_CJK_CLOSERS}])|\S+")
_SENTENCE_END = (".", "?", "!", "\u2026", *_CJK_END)
# What may follow the mark that ends a sentence, in any language: straight and curly quotes,
# guillemets and brackets.
_CLOSERS = "\"'\u2019\u00bb)]" + _CJK_CLOSERS
PAUSE_S = 1.0


@dataclass(frozen=True)
class Sentence:
    start: float
    end: float
    text: str


@dataclass
class _Word:
    start: float
    end: float
    text: str


# Each word of `text` with its time. `units` says how many timed words the aligner makes of
# it: none for a mark on its own, which stays with its neighbour, one per character in
# Chinese. A word the times do not reach keeps the last end there is, from `start_s` on: its
# time is lost, its text is not.
def _timed(text: str, units: Callable[[str], int], times: list[tuple[float, float]], start_s: float) -> list[_Word]:
    words: list[_Word] = []
    leading = ""
    taken, last = 0, start_s
    for token in _WORDS.findall(text):
        count = units(token)
        if not count:
            if words:
                words[-1].text += f" {token}"
            else:
                leading += f"{token} "
            continue
        mine = times[taken : taken + count]
        taken += count
        start, end = (mine[0][0], mine[-1][1]) if mine else (last, last)
        words.append(_Word(start, end, leading + token))
        leading = ""
        last = end
    return words


def _ends_sentence(word: _Word) -> bool:
    return word.text.rstrip(_CLOSERS).endswith(_SENTENCE_END)


# The aligner can time the first words of a sentence in the silence before it, where a pause
# would cut them off from the rest. A word with no speech under it, followed in its sentence by
# one with speech, is given that one's start.
def _up_to_speech(words: list[_Word], heard: Callable[[float, float], bool]) -> None:
    early: list[_Word] = []
    for word in words:
        if heard(word.start, word.end):
            for waiting in early:
                waiting.start = waiting.end = word.start
            early = []
        else:
            early.append(word)
        if _ends_sentence(word):
            early = []


# The words cut where a sentence ends and before a pause.
def _groups(words: list[_Word]) -> list[list[_Word]]:
    groups: list[list[_Word]] = []
    held: list[_Word] = []
    for word in words:
        if held and word.start - held[-1].end >= PAUSE_S:
            groups.append(held)
            held = []
        held.append(word)
        if _ends_sentence(word):
            groups.append(held)
            held = []
    if held:
        groups.append(held)
    return groups


# The aligner gives some words no length, and one set apart by pauses would be a segment that
# lasts nothing. Its words go with the next group, which then starts at their time; with the one
# before when they end a sentence or nothing comes after. A text with no other group stays as it
# is, so that none of it is lost.
def _lasting(groups: list[list[_Word]]) -> list[list[_Word]]:
    lasting: list[list[_Word]] = []
    waiting: list[_Word] = []
    for group in groups:
        if group[-1].end > group[0].start:
            lasting.append(waiting + group)
            waiting = []
        elif lasting and _ends_sentence(group[-1]):
            lasting[-1] += waiting + group
            waiting = []
        else:
            waiting += group
    if not waiting:
        return lasting
    if not lasting:
        return [waiting]
    lasting[-1] += waiting
    return lasting


def _sentence(words: list[_Word]) -> Sentence:
    return Sentence(words[0].start, max(words[-1].end, words[0].start), " ".join(word.text for word in words))


# `times` are the (start, end) of the aligner's words in order. `heard`, when known, says
# whether there is speech in a span of them. A text with no word in it, marks alone, is no
# speech and gives nothing.
def split(
    text: str,
    units: Callable[[str], int],
    times: list[tuple[float, float]],
    start_s: float,
    heard: Callable[[float, float], bool] | None = None,
) -> list[Sentence]:
    words = _timed(text, units, times, start_s)
    if heard:
        _up_to_speech(words, heard)
    return [_sentence(group) for group in _lasting(_groups(words))]
