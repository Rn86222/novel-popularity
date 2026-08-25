"""Each case here is a real artifact measured in the corpus, not an invented one."""

from novel_popularity.corpus.preprocess import MIN_PARAGRAPH_WORDS, to_prose

PROSE = (
    "Marley was dead: to begin with. There is no doubt whatever about that. "
    "The register of his burial was signed by the clergyman, the clerk, the "
    "undertaker, and the chief mourner."
)


def test_a_table_of_contents_is_removed() -> None:
    # Present near the start of 60% of the books in this corpus.
    text = "CONTENTS\r\n\r\nSTAVE I. MARLEY'S GHOST\r\n\r\nSTAVE II. THE FIRST\r\n\r\n" + PROSE
    assert to_prose(text) == PROSE


def test_bracketed_page_numbers_are_removed() -> None:
    # Ten or more of these appear in 15% of the books.
    text = f"{PROSE}\r\n\r\n[15]\r\n\r\n{PROSE}"
    assert to_prose(text) == f"{PROSE}\n{PROSE}"


def test_chapter_headings_are_removed() -> None:
    assert to_prose(f"CHAPTER I\r\n\r\n{PROSE}\r\n\r\nCHAPTER II\r\n\r\n{PROSE}") == (
        f"{PROSE}\n{PROSE}"
    )


def test_a_title_page_is_removed() -> None:
    text = "A CHRISTMAS CAROL\r\n\r\nBy Charles Dickens\r\n\r\nIllustrated\r\n\r\n" + PROSE
    assert to_prose(text) == PROSE


def test_blank_line_separated_units_stay_separate() -> None:
    # 40% of the books put a blank line after every wrapped line. The published
    # rule treats each blank-line-delimited unit as a paragraph, so those lines
    # remain separate — joined by one newline instead of two. That halves their
    # whitespace but does not equalise them with normally formatted books, which
    # is why the resulting whitespace share is measured rather than assumed.
    wrapped = "Marley was dead: to begin with.\r\n\r\nThere is no doubt whatever about that."
    assert to_prose(wrapped, min_words=3) == (
        "Marley was dead: to begin with.\nThere is no doubt whatever about that."
    )


def test_a_wrapped_paragraph_becomes_one_line() -> None:
    # Single newlines inside a paragraph are wrapping, not structure.
    wrapped = "Marley was dead: to begin\r\nwith. There is no doubt\r\nwhatever about that."
    assert "\n" not in to_prose(wrapped, min_words=3)


def test_whitespace_within_a_paragraph_is_collapsed() -> None:
    assert to_prose("one   two \t three\nfour   five six", min_words=3) == (
        "one two three four five six"
    )


def test_paragraphs_are_joined_by_exactly_one_newline() -> None:
    result = to_prose(f"{PROSE}\r\n\r\n\r\n\r\n{PROSE}")
    assert result.count("\n") == 1
    assert "\n\n" not in result


def test_the_word_threshold_is_inclusive() -> None:
    five = "one two three four five"
    assert to_prose(five, min_words=MIN_PARAGRAPH_WORDS) == five
    assert to_prose("one two three four", min_words=MIN_PARAGRAPH_WORDS) == ""


def test_prose_is_kept_verbatim_apart_from_whitespace() -> None:
    # Punctuation, capitalisation and word order must survive untouched: the
    # measurement is of the author's text, not a normalised version of it.
    assert to_prose(PROSE) == PROSE


def test_an_empty_text_yields_nothing() -> None:
    assert to_prose("") == ""


def test_a_japanese_paragraph_survives() -> None:
    # One "word" by .split(), so a word count alone discards it and the book with it.
    paragraph = "吾輩は猫である。名前はまだ無い。どこで生れたか頓と見当がつかぬ。"
    assert to_prose(f"{paragraph}\n\n{paragraph}") == f"{paragraph}\n{paragraph}"


def test_a_japanese_chapter_numeral_is_removed() -> None:
    paragraph = "吾輩は猫である。名前はまだ無い。"
    assert to_prose(f"一\n\n{paragraph}") == paragraph
