"""The narrative body of a Gutenberg HTML book, on small synthetic books."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from novel_popularity.corpus.gutenberg_html import GutenbergHtmlProse, extract_body
from novel_popularity.corpus.prose import Span

HEADER = (
    '<header class="pg-boilerplate pgheader" id="pg-header"><h2>The Project Gutenberg eBook of '
    '<span id="pg-title-no-subtitle">The Novel</span></h2>'
    '<div id="pg-start-separator"><span>*** START OF THE PROJECT GUTENBERG EBOOK ***</span>'
    "</div></header>"
)
FOOTER = (
    '<footer class="pg-boilerplate pgheader" id="pg-footer"><div id="pg-end-separator">'
    "<span>*** END OF THE PROJECT GUTENBERG EBOOK ***</span></div><p>Licence text.</p></footer>"
)


def book(body: str) -> str:
    return f"<html><head><title>t</title></head><body>{HEADER}{body}{FOOTER}</body></html>"


ENDING = " ".join(["The story ends here, long after it began."] * 10)
"""A last chapter of realistic length: back matter is cut only in its last quarter."""


def paragraphs(body: str) -> list[str]:
    return [p for _, ps in extract_body(book(body)).chapters for p in ps]


def titles(body: str) -> list[str]:
    return [title for title, _ in extract_body(book(body)).chapters]


NOVEL = """
<h1>THE TITLE</h1><h2>By An Author</h2>
<h2>CONTENTS</h2><table><tr><td>CHAPTER I</td><td>1</td></tr></table>
<h2>PREFACE</h2><p>The editor explains the text at some length here.</p>
<h2>CHAPTER I</h2><h3>THE BEGINNING</h3>
<p><span class="pagenum">[Pg 1]</span>It was a dark night.</p>
<p>She said no.</p>
<h2>CHAPTER II</h2>
<p>Morning came.</p>
<h2>NOTES</h2><p>Note on chapter one, which is not narrative.</p>
"""


class TestBody:
    def test_the_body_runs_from_the_first_to_the_last_chapter(self) -> None:
        assert paragraphs(NOVEL) == ["It was a dark night.", "She said no.", "Morning came."]

    def test_each_chapter_heading_opens_a_chapter(self) -> None:
        assert titles(NOVEL) == ["CHAPTER I / THE BEGINNING", "CHAPTER II"]

    def test_a_contents_table_does_not_swallow_the_first_chapter(self) -> None:
        # With the table dropped, CONTENTS and CHAPTER I are adjacent headings.
        body = "<h2>CONTENTS</h2><table><tr><td>x</td></tr></table><h2>CHAPTER I</h2><p>Text.</p>"
        assert paragraphs(body) == ["Text."]

    def test_a_bare_numeral_heading_is_a_chapter(self) -> None:
        assert titles("<h2>I.</h2><p>One.</p><h2>II.</h2><p>Two.</p>") == ["I.", "II."]

    def test_an_undivided_work_is_extracted_without_chapters(self) -> None:
        # Title page lines are short; the work opens with a paragraph of prose.
        opening = "It was late. " * 20
        body = f"<h1>THE SNOW WITCH</h1><p>NEW YORK</p><p>{opening}</p><p>She left.</p>"
        extraction = extract_body(book(body))
        assert not extraction.chaptered
        assert [p for _, ps in extraction.chapters for p in ps] == [opening.strip(), "She left."]

    def test_dialogue_before_the_first_long_paragraph_is_kept(self) -> None:
        opening = "It was late. " * 20
        body = f"<h1>THE SNOW WITCH</h1><p>NEW YORK</p><p>\u201cHi!\u201d</p><p>{opening}</p>"
        assert paragraphs(body) == ["\u201cHi!\u201d", opening.strip()]

    def test_an_undivided_work_is_its_largest_stretch_between_matter_headings(self) -> None:
        # Idealia (67641): an unheaded note, a preface, then the story.
        note = "This story was written by a friend. " * 6
        story = "It was a bright morning in Resthaven. " * 30
        body = f"<p>{note}</p><h2>PREFACE</h2><p>{note}</p><h2>IDEALIA</h2><p>{story}</p>"
        assert paragraphs(body) == [story.strip()]

    def test_a_book_without_prose_is_refused(self) -> None:
        extraction = extract_body(book("<h2>The Snow Witch.</h2><p>Once upon a time.</p>"))
        assert extraction.failure == "no prose"
        assert extraction.chapters == ()

    def test_a_subheading_inside_a_chapter_does_not_split_it(self) -> None:
        body = (
            "<h2>CHAPTER I</h2><p>One.</p><h4>A Letter</h4><p>Two.</p>"
            "<h2>CHAPTER II</h2><p>Three.</p>"
        )
        assert extract_body(book(body)).chapters[0] == ("CHAPTER I", ("One.", "Two."))


class TestBackMatter:
    def test_another_work_after_the_last_chapter_is_dropped(self) -> None:
        # From 14882: the publisher's notices of the author's other books.
        body = (
            "<h2>CHAPTER I</h2><p>The story ends.</p>"
            "<h2>The Wilderness Castaways</h2><h5>By DILLON WALLACE</h5>"
            "<p>A thrilling tale of the north.</p>"
        )
        assert paragraphs(body) == ["The story ends."]

    def test_a_titled_section_after_the_last_numbered_one_is_kept(self) -> None:
        # The Shaving of Shagpat: BOOK I, then titled sections of the same story.
        body = "<h2>BOOK I</h2><p>It began.</p><h2>THE BETROTHAL</h2><p>It went on.</p>"
        assert paragraphs(body) == ["It began.", "It went on."]

    def test_an_unmarked_first_chapter_is_kept_when_numbering_starts_at_two(self) -> None:
        # Magazine stories such as The Soul Eaters open chapter I under the title.
        body = (
            "<h1>THE SOUL EATERS</h1><p>It began.</p>"
            "<h2>II</h2><p>It went on.</p><h2>III</h2><p>It ended.</p>"
        )
        assert paragraphs(body) == ["It began.", "It went on.", "It ended."]

    def test_the_body_starts_at_the_chapter_that_begins_the_numbering(self) -> None:
        # In the volcano's mouth (68164): the sequel's last chapter is quoted up front.
        body = (
            "<h2>Chapter XXXII. All's Well</h2><p>Teaser.</p>"
            "<h2>CHAPTER I.</h2><p>It began.</p><h2>CHAPTER II.</h2><p>It ended.</p>"
        )
        assert paragraphs(body) == ["It began.", "It ended."]

    def test_a_bare_number_out_of_sequence_is_not_a_chapter(self) -> None:
        body = "<h2>L. FRANK BAUM</h2><p>Author of Oz.</p><h2>I.</h2><p>Dorothy woke.</p>"
        assert titles(body) == ["I."]

    def test_the_end_closes_the_last_chapter(self) -> None:
        body = f"<h2>CHAPTER I</h2><p>{ENDING}</p><p>THE END.</p><p>Printed in Bavaria.</p>"
        assert paragraphs(body) == [ENDING]

    def test_a_publishers_catalogue_without_headings_is_cut(self) -> None:
        catalogue = "".join(
            f"<p>A Book Number {i}. In One Volume, 12mo., Price 5s.</p><p>Much praised.</p>"
            for i in range(3)
        )
        body = f"<h2>CHAPTER I</h2><p>The story ends here at last.</p><p>LONDON:</p>{catalogue}"
        assert paragraphs(body) == ["The story ends here at last."]

    def test_one_price_in_the_story_does_not_cut_it(self) -> None:
        body = "<h2>CHAPTER I</h2><p>He paid the price of it.</p><p>Then he went home.</p>"
        assert paragraphs(body) == ["He paid the price of it.", "Then he went home."]


class TestInlineNoise:
    def chapter(self, inner: str) -> list[str]:
        return paragraphs(f"<h2>CHAPTER I</h2>{inner}")

    def test_page_numbers_are_removed(self) -> None:
        assert self.chapter('<p>one <span class="pagenum">[Pg 5]</span>two</p>') == ["one two"]

    def test_a_footnote_anchor_and_its_note_are_removed(self) -> None:
        inner = (
            '<p>A word.<a class="fnanchor" href="#fn1">[1]</a> More.</p>'
            '<div class="footnote"><p>[1] The note.</p></div>'
        )
        assert self.chapter(inner) == ["A word. More."]

    def test_a_typed_footnote_is_removed_even_across_paragraphs(self) -> None:
        inner = "<p>He spoke. [Footnote: A note that quotes</p><p>a verse.] Then left.</p>"
        assert self.chapter(inner) == ["He spoke.", "Then left."]

    def test_a_typed_note_in_braces_is_removed(self) -> None:
        inner = "<p>He ran. {Illustration: Pa Kicked the Dog.} Then stopped.</p>"
        assert self.chapter(inner) == ["He ran. Then stopped."]

    def test_brackets_left_by_a_lettered_anchor_are_removed(self) -> None:
        assert self.chapter('<p>"Oksunae!"[<a href="#A">A</a>]</p>') == ['"Oksunae!"']

    def test_an_authors_gloss_in_brackets_is_kept(self) -> None:
        assert self.chapter("<p>skordon! [garlic] he said.</p>") == ["skordon! [garlic] he said."]

    def test_illustrations_and_captions_are_removed(self) -> None:
        inner = (
            '<div class="figcenter"><img src="a.jpg" alt="A boy"><p class="caption">'
            "THE BOY RAN.</p></div><p>Text.</p>"
        )
        assert self.chapter(inner) == ["Text."]

    def test_a_thought_break_is_not_a_paragraph(self) -> None:
        assert self.chapter("<p>One.</p><p>* * *</p><p>Two.</p>") == ["One.", "Two."]

    def test_a_drop_capital_drawn_as_an_image_is_restored(self) -> None:
        inner = '<div class="figleft"><img alt="T" src="t.jpg"></div><p>here was once.</p>'
        assert self.chapter(inner) == ["There was once."]

    def test_a_drop_cap_is_joined_to_its_word(self) -> None:
        assert self.chapter('<p><span class="dropcap">T</span>HERE was once.</p>') == [
            "THERE was once."
        ]

    def test_a_line_break_inside_a_paragraph_is_kept(self) -> None:
        assert self.chapter("<p>Dear Sir,<br>I write.</p>") == ["Dear Sir,\nI write."]

    def test_a_stanza_is_one_paragraph_of_lines(self) -> None:
        inner = (
            '<div class="poem"><div class="stanza"><span class="i0">Line one,<br></span>'
            '<span class="i0">line two.<br></span></div></div>'
        )
        assert self.chapter(inner) == ["Line one,\nline two."]


class Whole:
    """Each paragraph is one sentence."""

    label = "whole"

    @property
    def settings(self) -> dict[str, object]:
        return {}

    def __call__(self, paragraphs: Sequence[str]) -> list[list[Span]]:
        return [[(0, len(p))] for p in paragraphs]


class TestPreprocessor:
    def test_a_refused_book_yields_no_text_and_says_why(self) -> None:
        prose = GutenbergHtmlProse(Whole()).to_prose(book("<p>No headings.</p>"))
        assert prose.text == ""
        assert prose.report["failure"] == "no prose"

    def test_an_undivided_work_claims_no_chapters(self) -> None:
        prose = GutenbergHtmlProse(Whole()).to_prose(book(f"<p>{'It was late. ' * 20}</p>"))
        assert prose.chapters == ()
        assert len(prose.paragraphs) == 1


def test_chapters_written_as_paragraphs_are_found() -> None:
    body = '<p class="chapter">CHAPTER I.</p><p>One.</p><p>CHAPTER II.</p><p>Two.</p>'
    assert titles(body) == ["CHAPTER I.", "CHAPTER II."]


def test_a_heading_linked_back_to_the_contents_keeps_its_text() -> None:
    # Files generated by docutils (The Postmaster, 37482).
    body = '<h2><a class="toc-backref" href="#id1">CHAPTER I</a></h2><p>It began.</p>'
    assert titles(body) == ["CHAPTER I"]


def test_prose_under_a_contents_heading_whose_list_was_a_table_is_kept() -> None:
    # Doctor Rabbit (18667): the list of illustrations is a table, and no heading follows.
    story = "Doctor Rabbit went out one morning. " * 12
    body = f"<h2>Illustrations</h2><table><tr><td>A</td></tr></table><p>Hi there.</p><p>{story}</p>"
    assert paragraphs(body) == ["Hi there.", story.strip()]


def test_a_dedication_above_the_repeated_title_does_not_take_the_work_with_it() -> None:
    # Balzac's Study of a Woman (1373): the dedication heading sits right above the title.
    story = "The Marquise was a woman of the world. " * 12
    body = f"<h3>DEDICATION To the Marquis di Negro.</h3><h3>THE NOVEL</h3><p>{story}</p>"
    assert paragraphs(body) == [story.strip()]


def test_a_chapter_title_starting_with_by_is_not_a_byline() -> None:
    body = "<h2>CHAPTER I</h2><p>One.</p><h2>CHAPTER II</h2><h3>By a Ruse.</h3><p>Two.</p>"
    assert extract_body(book(body)).bylines_in_body == 0


def test_a_numbering_restarted_under_a_new_title_is_recorded() -> None:
    # Questionable Shapes (9458): three novelettes, each numbered from I.
    body = (
        "<h2>I.</h2><p>One.</p><h2>II.</h2><p>Two.</p>"
        "<h2>THE TIME-TOWER</h2><h2>I.</h2><p>Three.</p>"
    )
    markers = extract_body(book(body)).markers
    assert [(m.number, m.titled) for m in markers] == [(1, False), (2, False), (1, True)]


def test_a_book_division_restarting_chapters_is_recorded_as_such() -> None:
    body = (
        "<h2>BOOK I</h2><h3>CHAPTER I</h3><p>One.</p><h2>BOOK II</h2><h3>CHAPTER I</h3><p>Two.</p>"
    )
    markers = extract_body(book(body)).markers
    assert [(m.number, m.within) for m in markers] == [(1, None), (1, "book")]
    assert extract_body(book(body)).restarts_under_new_title == 0


def test_chapters_restarted_under_a_numbered_part_stay_one_work() -> None:
    # Adrian Savage (56577): parts are numbered "II THE DRAWINGS", chapters "CHAPTER I".
    body = "<h2>CHAPTER I</h2><p>One.</p><h2>II THE DRAWINGS</h2><h2>CHAPTER I</h2><p>Two.</p>"
    assert extract_body(book(body)).restarts_under_new_title == 0


def test_story_divisions_are_separate_works() -> None:
    # Luck at the Diamond Fields (37619): "Story 2.", "Story 3.", each with chapters.
    body = (
        "<h2>Story 1.</h2><h3>Chapter One.</h3><p>A.</p>"
        "<h2>Story 2.</h2><h3>Chapter One.</h3><p>B.</p>"
    )
    assert extract_body(book(body)).restarts_under_new_title == 1


@pytest.mark.parametrize(
    "tail",
    [
        "<p>Transcriber\u2019s Note: This story appeared in Adventure magazine.</p>",
        "<p>End of THE MONASTERY.</p><p>Printed by Cassell &amp; Company.</p>",
        "<p>Page 204 raised some cain changed to raised some Cain</p>",
        "<p>| Chapter 1 | | Chapter 2 | | Chapter 3 |</p>",
        "<p>GROSSET &amp; DUNLAP, Publishers</p>",
        "<p>Write for a Complete List of A. L. Burt Company\u2019s Popular Copyright Fiction</p>",
        "<p>By MARY CATHERINE CROWLEY\nAuthor of \u201cA Daughter of New France\u201d</p>",
        "<p>Note: I have made the following changes. PAGE LINE ORIGINAL CHANGED TO</p>",
    ],
)
def test_back_matter_without_a_heading_is_cut(tail: str) -> None:
    assert paragraphs(f"<h2>CHAPTER I</h2><p>{ENDING}</p>{tail}") == [ENDING]


@pytest.mark.parametrize(
    "last",
    [
        "\u201cEnd of the world!\u201d said he.",
        "He read about it in the press next morning.",
        "He left the house. by the river.",
    ],
)
def test_a_closing_sentence_that_looks_like_back_matter_is_kept(last: str) -> None:
    assert paragraphs(f"<h2>CHAPTER I</h2><p>It began.</p><p>{last}</p>") == ["It began.", last]


def test_a_transcribers_note_at_the_head_of_an_undivided_work_does_not_end_it() -> None:
    story = "The ship came down on the red plain. " * 12
    body = f"<p>Transcriber's Note: This etext was produced from Astounding.</p><p>{story}</p>"
    assert paragraphs(body) == [story.strip()]


def test_an_end_marker_inside_the_work_does_not_end_it() -> None:
    day = "The company told tales in the garden. " * 12
    body = f"<p>{day}</p><p>End of the First Day.</p><p>{day}</p><p>{day}</p><p>{day}</p>"
    assert len(paragraphs(body)) == 5


def test_a_stray_price_in_dialogue_does_not_start_a_catalogue() -> None:
    # Sudden Jim (44079): the story went on after this line, then ended in advertisements.
    story = [f"<p>Jim went on with the story, line {i}.</p>" for i in range(20)]
    ads = "".join(
        f"<p>The Ranch Girls, volume {i}. Cloth, 12mo. Price $1.25.</p>" for i in range(8)
    )
    opening = "<p>\u201cHis price was exorbitant,\u201d he shouted.</p>"
    body = f"<h2>CHAPTER I</h2>{opening}{''.join(story)}{ads}"
    assert len(paragraphs(body)) == 21


@pytest.mark.parametrize("marker", ["END OF VOLUME IV.", "The End of the First Letter."])
def test_the_end_of_a_division_does_not_end_the_work(marker: str) -> None:
    rest = "".join(f"<p>{ENDING}</p>" for _ in range(2))
    body = f"<h2>CHAPTER I</h2>{rest * 4}<p>{marker}</p>{rest}"
    assert len(paragraphs(body)) == 11


def test_a_short_last_sentence_is_not_taken_for_a_catalogue_label() -> None:
    # When I Was Czar (63320): the last line of the story sat right above the advertisements.
    ads = "".join(
        f"<p>The Ranch Girls, volume {i}. Cloth, 12mo. Price $1.25.</p>" for i in range(8)
    )
    body = f"<h2>CHAPTER I</h2><p>{ENDING}</p><p>And we did.</p><p>LONDON:</p>{ads}"
    assert paragraphs(body) == [ENDING, "And we did."]


def test_a_chapter_heading_written_as_a_link_is_not_taken_for_a_footnote() -> None:
    # The Tragic Muse (20085): "I", "V" and "X" alone were dropped as footnote anchors.
    body = "".join(
        f'<h2><a href="#c{n}">{n}</a>.</h2><p>Text.</p>' for n in ["I", "II", "III", "IV", "V"]
    )
    assert titles(body) == ["I.", "II.", "III.", "IV.", "V."]


def test_a_title_that_reads_as_back_matter_still_opens_the_work() -> None:
    story = "The ship lay at anchor in the river. " * 12
    document = book(f"<h1>The End of the Tether</h1><p>{story}</p>")
    document = document.replace(">The Novel<", ">The End of the Tether<")
    assert [p for _, ps in extract_body(document).chapters for p in ps] == [story.strip()]


def test_a_chapter_title_that_reads_as_matter_keeps_its_chapter() -> None:
    # The Moon Pool (765): chapter XII, "The End of the Journey", was dropped as back matter.
    body = "".join(
        f"<h2>CHAPTER {n}</h2><h3>{t}</h3><p>Text {n}.</p>"
        for n, t in [("I", "Dawn"), ("II", "The End of the Journey"), ("III", "Dusk")]
    )
    assert paragraphs(body) == ["Text I.", "Text II.", "Text III."]


def test_chapters_numbered_through_the_books_follow_each_book_heading() -> None:
    # The Tragic Muse (20085): chapters VII on, under BOOK SECOND, were not taken as chapters.
    first = "".join(f"<h2>{n}</h2><p>Text {n}.</p>" for n in ["I", "II", "III", "IV", "V"])
    second = "".join(f"<h2>{n}</h2><p>Text {n}.</p>" for n in ["VI", "VII"])
    body = f"<h2>BOOK FIRST</h2>{first}<h2>BOOK SECOND</h2>{second}"
    assert titles(body)[-2:] == ["VI", "VII"]


def test_numbered_notes_after_the_story_are_not_chapters() -> None:
    # Henry of Ofterdingen (31873): the notes are headed "I.", "II.", "III.".
    story = "".join(f"<h2>{n}.</h2><p>Text {n}.</p>" for n in ["I", "II"])
    notes = "".join(f"<h2>{n}.</h2><p>Note {n}.</p>" for n in ["I", "II"])
    assert paragraphs(f"{story}<h2>NOTES.</h2>{notes}") == ["Text I.", "Text II."]


def test_chapters_restarting_at_two_under_a_book_heading_are_kept() -> None:
    # The 13th District (62902): "BOOK II BY THE PEOPLE I" opens chapter I of book two.
    first = "".join(f"<h2>{n}</h2><p>Text {n}.</p>" for n in ["I", "II", "III", "IV", "V"])
    body = f"{first}<h2>BOOK II BY THE PEOPLE I</h2><p>Text.</p><h2>II</h2><p>Text.</p>"
    assert titles(body)[-1] == "II"


def test_the_pronoun_i_does_not_open_chapter_one() -> None:
    # The Tinder-Box (14863).
    body = (
        "<h2>CHAPTER I</h2><p>Text.</p><h2>I DEDICATE THIS BOOK TO HANNAH</h2><p>More.</p>"
        "<h2>CHAPTER II</h2><p>On.</p>"
    )
    assert titles(body) == ["CHAPTER I", "CHAPTER II"]


@pytest.mark.parametrize("between", ["<h2>The End of the Tale</h2>", "<h2>THE NOVEL.</h2>"])
def test_numbering_begun_again_under_an_end_or_the_books_title_is_one_work(between: str) -> None:
    # Tristram Shandy (39270) and Dangerous Connections (45512).
    run = "".join(f"<h2>CHAPTER {n}</h2><p>Text.</p>" for n in ["I", "II"])
    assert extract_body(book(f"{run}{between}{run}")).restarts_under_new_title == 0


def test_a_chapter_heading_inside_an_illustration_is_kept() -> None:
    # The Tale of Buster Bumblebee (18662).
    body = "".join(
        f'<div class="figcenter"><img alt=""><h2>CHAPTER {n}</h2></div><p>Text {n}.</p>'
        for n in ["I", "II"]
    )
    assert titles(body) == ["CHAPTER I", "CHAPTER II"]


def test_an_epilogue_alone_does_not_start_the_body() -> None:
    # Love Among the Chickens (20532): chapters with titles only, then an epilogue.
    story = "Ukridge had a scheme for keeping chickens on a farm. " * 8
    body = f"<h2>UKRIDGE'S SCHEME</h2><p>{story}</p><h2>EPILOGUE</h2><p>They wed.</p>"
    assert paragraphs(body)[0] == story.strip()


def test_a_long_catalogue_after_the_end_is_cut() -> None:
    # Marjorie Dean, High School Senior (36325): the catalogue outweighs the last chapter.
    ads = "".join(
        f"<p>Marjorie Dean, College Freshman. A story for girls, volume {i}.</p>" for i in range(40)
    )
    body = f"<h2>CHAPTER I</h2><p>{ENDING}</p><p>THE END</p>{ads}"
    assert paragraphs(body) == [ENDING]


def test_a_heading_linked_back_to_toc_keeps_its_number() -> None:
    # Heidi (20781): "XXI<a href="#toc">ToC</a>".
    body = "".join(f'<h2>{n}<a href="#toc">ToC</a></h2><p>Text.</p>' for n in ["I", "II"])
    assert titles(body) == ["I", "II"]


def test_unnumbered_titles_in_chapter_elements_are_chapters() -> None:
    # The Warlord of Mars (68): <div class="chapter"><h2>ON THE RIVER ISS</h2>.
    body = "".join(
        f'<div class="chapter"><h2>{t}</h2><p>{ENDING}</p></div>'
        for t in ["ON THE RIVER", "THE TOWER"]
    )
    assert titles(body) == ["ON THE RIVER", "THE TOWER"]


def test_a_heading_with_spaced_letters_is_read_as_a_word() -> None:
    # Tristram Shandy (1079): "C H A P. I".
    body = "".join(f"<h2>C H A P. {n}</h2><p>Text.</p>" for n in ["I", "II"])
    assert titles(body) == ["CHAP. I", "CHAP. II"]


def test_a_lone_bare_number_does_not_divide_an_undivided_work() -> None:
    # The Purple Cloud (11229): a line "I." deep in an undivided narrative.
    body = f"<p>{ENDING}</p><p>I.</p><p>{ENDING}</p>"
    assert paragraphs(body) == [ENDING, ENDING]


def test_a_table_that_lays_out_the_text_is_read() -> None:
    # The Power and the Glory (10068): the whole book is in one table.
    body = f"<table><tr><td><h2>CHAPTER I</h2><p>{ENDING * 8}</p></td></tr></table>"
    assert paragraphs(body) == [ENDING * 8]


def test_a_note_in_its_own_element_does_not_take_the_story_with_it() -> None:
    # A Slave is a Slave (20726): <div><h4>Transcriber's Note</h4><p>...</p></div> then the story.
    body = f"<div><h4>Transcriber's Note</h4><p>Produced from Analog.</p></div><p>{ENDING}</p>"
    assert paragraphs(body) == [ENDING]


def test_prose_above_the_first_chapter_element_is_kept() -> None:
    # The Castlecourt Diamond Mystery (64934): the first statement is outside the chapter divs.
    chapters = "".join(f'<div class="chapter"><h2>{t}</h2><p>{ENDING}</p></div>' for t in "AB")
    assert paragraphs(f"<h2>CONTENTS</h2><p>{ENDING}</p>{chapters}") == [ENDING] * 3


def test_a_contents_list_laid_out_as_headings_does_not_start_the_body() -> None:
    # The Power and the Glory (10068): "I." over its title, ..., then CHAPTER I.
    contents = "".join(f"<h3>{n}.</h3><p>A TITLE</p>" for n in ["I", "II", "III"])
    chapters = "".join(f"<h2>CHAPTER {n}</h2><p>{ENDING}</p>" for n in ["I", "II", "III"])
    assert paragraphs(contents + chapters) == [ENDING] * 3


def test_a_drop_capital_set_against_a_word_in_capitals_is_restored() -> None:
    # Pride and Prejudice (1342): <img alt="M"></span>R. BENNET was ...
    inner = '<p><span><img alt="M" src="m.png"></span>R. BENNET was there.</p>'
    assert paragraphs(f"<h2>CHAPTER I</h2>{inner}<h2>CHAPTER II</h2><p>On.</p>")[0] == (
        "MR. BENNET was there."
    )


def test_a_title_page_and_a_sidenote_are_not_text() -> None:
    # Collision Orbit (64746) puts the magazine's teaser on the title page; The Heads of Apex
    # (29046) puts it in a sidenote.
    body = (
        '<div class="titlepage"><h1>The Novel</h1><h2>By A. Writer</h2>'
        "<p>A girl, a spacer, an asteroid!</p></div>"
        f'<div class="sidenote">Far under the sea-floor goes the hero.</div><p>{ENDING}</p>'
    )
    assert paragraphs(body) == [ENDING]
