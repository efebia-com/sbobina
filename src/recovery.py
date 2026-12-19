# A piece the model stopped early on, heard again in two halves.
#
# Qwen3-ASR's port ends a piece as soon as its tokens repeat, which words said twice can do
# too, or at its token budget, and what follows in the piece is not written. A shorter piece has
# less that can repeat in it. The halves replace the partial text only when they hold most of it
# and get as far into the piece: checks on two decodes of the same speech, which make a loss
# unlikely and cannot tell that nothing is missing.

from collections.abc import Callable
from dataclasses import dataclass
from difflib import SequenceMatcher

import numpy as np

from audio import RATE, quietest
from log import log
from segments import CutShort, Spoken


# A piece is halved, and a half that stops early is halved in its turn, this many times at
# most: at most 6 more decodes for one piece.
DEPTH = 2
# A piece no longer than this is not halved: a few seconds give the model little to go on.
SHORTEST_S = 6.0
# The cut falls in this part of the piece, at its quietest, so that neither half is tiny.
_CUT_FROM, _CUT_TO = 0.3, 0.7
# The words of the partial text must be in what is heard again, in their order, but for one in
# this many: two decodes of the same speech differ by a few words (a number written out, a
# hesitation), and a stretch that the second try did not write is more than that.
_ONE_IN = 10
# They differ by a couple of words however short the speech is: a short partial text may miss
# this many, never more than a quarter of its words, and only for a text with more words.
SHORT_MISSING = 2
# It must also get as far into the piece as the partial text did, less this: the aligner's
# times for one word move by a few tenths of a second from one decode to another.
SLACK_S = 1.0


# A word the aligner timed, without its punctuation and in one case, with speech under it.
@dataclass(frozen=True)
class Timed:
    text: str
    end: float


# What the model made of a piece: its segments, its words, and a CutShort for each part of it
# that may still be missing speech.
@dataclass(frozen=True)
class Take:
    spoken: list[Spoken]
    words: list[Timed]
    cuts: list[CutShort]


# A piece and the second it starts at, through the model once.
type Hear = Callable[[np.ndarray, float], Take]
# Whether there is anything to hear in a piece starting at that second.
type Worth = Callable[[np.ndarray, float], bool]


# The words with each run said over again counted once, however long the run: text repeated
# by a model going round in circles must not pass for more text.
def _once(words: list[Timed]) -> list[Timed]:
    kept: list[Timed] = []
    texts: list[str] = []
    for word in words:
        kept.append(word)
        texts.append(word.text)
        for size in range(1, len(texts) // 2 + 1):
            if texts[-size:] == texts[-2 * size : -size]:
                del kept[-size:], texts[-size:]
                break
    return kept


# How many words of `old` are in `new` too, in the same order.
def _found(old: list[Timed], new: list[Timed]) -> int:
    matcher = SequenceMatcher(None, [word.text for word in old], [word.text for word in new], autojunk=False)
    return sum(block.size for block in matcher.get_matching_blocks())


# Whether `again` can stand for `before`, repetitions counted once in both. With parts still
# cut it has to bring more words, not only as many: else the partial text is as good.
def _as_good(again: Take, before: Take) -> bool:
    new, old = _once(again.words), _once(before.words)
    missing = len(old) - _found(old, new)
    usual = len(old) // _ONE_IN
    if missing > max(usual, min(SHORT_MISSING, len(old) // 4)):
        return False
    # With parts still cut, or more words missing than usual, only more words make up for it.
    if not new or ((again.cuts or missing > usual) and len(new) <= len(old)):
        return False
    return not old or max(word.end for word in new) >= max(word.end for word in old) - SLACK_S


# The two halves of a piece that was cut for `reason`, each heard as a piece of its own.
def _in_halves(samples: np.ndarray, offset: float, reason: str, *, hear: Hear, worth: Worth, depth: int) -> Take:
    seconds = samples.size / RATE
    middle = quietest(samples, _CUT_FROM * seconds, _CUT_TO * seconds)
    spoken: list[Spoken] = []
    words: list[Timed] = []
    cuts: list[CutShort] = []
    for first, half in ((0, samples[:middle]), (middle, samples[middle:])):
        at_s = offset + first / RATE
        if not worth(half, at_s):
            continue
        take = hear_all(half, at_s, hear=hear, worth=worth, depth=depth)
        spoken += take.spoken
        words += take.words
        # A half of a piece the model could not finish, with something to hear and nothing
        # written for it, is not known to be done.
        cuts += take.cuts if take.words or take.cuts else [CutShort(reason, at_s)]
    return Take(spoken, words, cuts)


# A piece through the model, and again in halves where it stopped early.
def hear_all(samples: np.ndarray, offset: float, *, hear: Hear, worth: Worth, depth: int = DEPTH) -> Take:
    take = hear(samples, offset)
    if not take.cuts or not depth or samples.size <= SHORTEST_S * RATE:
        return take
    reason = take.cuts[0].reason
    try:
        again = _in_halves(samples, offset, reason, hear=hear, worth=worth, depth=depth - 1)
    except Exception:  # noqa: BLE001
        # Best effort: a second try that fails (memory, the aligner) must not cost the text
        # there already is, which keeps its warning.
        log.exception("a piece cut short could not be heard again", in_stretch_s=round(offset, 3))
        return take
    replaced = _as_good(again, take)
    old, new = _once(take.words), _once(again.words)
    # Counts and no text: what it takes to judge the thresholds above on real audio. The second
    # is counted from the start of the stretch, not of the recording.
    log.info(
        "a piece cut short was heard again",
        in_stretch_s=round(offset, 3),
        reason=reason,
        replaced=replaced,
        partial_words=len(old),
        new_words=len(new),
        partial_words_found=_found(old, new),
        parts_still_cut=len(again.cuts),
    )
    return again if replaced else take
