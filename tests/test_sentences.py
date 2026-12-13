import unicodedata

from sentences import Sentence, split


_FULL_STOP = chr(0x3002)


# What the aligner counts in a word, as the port's tokenizer does: nothing for marks alone, one
# for each Chinese character, one for a run of other letters and digits.
def _units(word: str) -> int:
    kept = [char for char in word if char == "'" or unicodedata.category(char)[0] in "LN"]
    count, inside = 0, False
    for char in kept:
        chinese = unicodedata.name(char, "").startswith("CJK")
        count += chinese or not inside
        inside = not chinese
    return count


# One second a word, half of it spoken, from `start_s`.
def _times(count: int, start_s: float = 0.0) -> list[tuple[float, float]]:
    return [(start_s + index, start_s + index + 0.5) for index in range(count)]


def test_a_segment_ends_where_a_sentence_does_and_the_text_is_not_changed() -> None:
    text = "Ciao a tutti.  Come va? Bene"

    said = split(text, _units, _times(6), 0.0)

    assert said == [Sentence(0.0, 2.5, "Ciao a tutti."), Sentence(3.0, 4.5, "Come va?"), Sentence(5.0, 5.5, "Bene")]
    assert " ".join(sentence.text for sentence in said) == " ".join(text.split())


def test_a_pause_of_a_second_ends_a_segment_and_a_shorter_one_does_not() -> None:
    times = [(0.0, 0.5), (1.4, 2.0), (3.0, 3.5)]

    assert split("uno due tre", _units, times, 0.0) == [Sentence(0.0, 2.0, "uno due"), Sentence(3.0, 3.5, "tre")]


# A word the aligner gave no length, with a pause on both sides.
def test_a_word_that_lasts_nothing_between_pauses_starts_the_next_segment() -> None:
    times = [(0.0, 0.5), (2.0, 2.0), (3.5, 4.0)]

    said = split("Prima. Poi dopo", _units, times, 0.0)

    assert said == [Sentence(0.0, 0.5, "Prima."), Sentence(2.0, 4.0, "Poi dopo")]


def test_a_word_that_lasts_nothing_and_ends_a_sentence_stays_with_the_one_before() -> None:
    times = [(0.0, 0.5), (0.6, 1.0), (4.0, 4.0), (4.0, 4.5)]

    said = split("allacciare i vestiti. Secondo", _units, times, 0.0)

    assert said == [Sentence(0.0, 4.0, "allacciare i vestiti."), Sentence(4.0, 4.5, "Secondo")]


def test_a_last_word_that_lasts_nothing_stays_with_the_segment_before() -> None:
    assert split("uno due", _units, [(0.0, 0.5), (3.0, 3.0)], 0.0) == [Sentence(0.0, 3.0, "uno due")]


def test_with_nothing_before_it_a_sentence_that_lasts_nothing_starts_the_next() -> None:
    assert split("Sì. Allora", _units, [(0.0, 0.0), (2.0, 2.5)], 0.0) == [Sentence(0.0, 2.5, "Sì. Allora")]


def test_words_that_last_nothing_in_a_row_go_on_together() -> None:
    times = [(0.0, 0.0), (2.0, 2.0), (4.0, 4.5)]

    assert split("Con 22 anni", _units, times, 0.0) == [Sentence(0.0, 4.5, "Con 22 anni")]


def test_a_mark_on_its_own_stays_with_its_neighbour() -> None:
    text = "- Sì ... certo - no"

    said = split(text, _units, _times(3), 0.0)

    assert [sentence.text for sentence in said] == ["- Sì ...", "certo - no"]


def test_a_quote_after_the_mark_still_ends_the_sentence() -> None:
    said = split('Disse "basta." Poi tacque', _units, _times(4), 0.0)

    assert [sentence.text for sentence in said] == ['Disse "basta."', "Poi tacque"]


# Nothing said may be lost because a time is missing.
def test_words_the_times_do_not_reach_keep_the_last_end() -> None:
    assert split("uno due tre", _units, [(2.0, 2.5)], 1.0) == [Sentence(2.0, 2.5, "uno due tre")]
    assert split("uno due", _units, [], 1.0) == [Sentence(1.0, 1.0, "uno due")]


def test_chinese_sentences_end_at_their_own_full_stop_with_no_space_after_it() -> None:
    text = f"你好{_FULL_STOP}再见{_FULL_STOP}"

    said = split(text, _units, _times(4), 0.0)

    assert said == [Sentence(0.0, 1.5, f"你好{_FULL_STOP}"), Sentence(2.0, 3.5, f"再见{_FULL_STOP}")]


# The aligner times "Python<stop>OK" as one word: cutting it in two would shift every time after.
def test_a_chinese_mark_inside_a_latin_run_does_not_cut_it() -> None:
    text = f"Python{_FULL_STOP}OK fine"

    assert [sentence.text for sentence in split(text, _units, _times(2), 0.0)] == [text]


def test_marks_alone_are_no_speech() -> None:
    assert split(" ... - ", _units, [], 0.0) == []
    assert split("", _units, [], 0.0) == []


_SPEECH_FROM_S = 2.0


def _from_two(_start: float, end: float) -> bool:
    return end > _SPEECH_FROM_S


def test_words_timed_in_the_silence_before_their_sentence_start_where_the_speech_does() -> None:
    times = [(0.0, 0.1), (0.1, 0.2), (2.5, 3.0), (3.0, 3.5)]

    said = split("Il pa amb oli.", _units, times, 0.0, _from_two)

    assert said == [Sentence(2.5, 3.5, "Il pa amb oli.")]


def test_a_sentence_whole_in_the_silence_stays_there() -> None:
    times = [(0.0, 0.5), (2.5, 3.0)]

    said = split("Grazie. Ciao.", _units, times, 0.0, _from_two)

    assert said == [Sentence(0.0, 0.5, "Grazie."), Sentence(2.5, 3.0, "Ciao.")]
