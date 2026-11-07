import pandas as pd
import pytest

from data_processing import (
    clean_text,
    dedup_key,
    ends_cleanly,
    has_broken_chars,
    is_translated,
    select_top_posts,
)


def test_has_broken_chars():
    assert has_broken_chars("My first signing?! �� All jokes aside.")
    assert not has_broken_chars("My first signing?! 🎉 All jokes aside.")


class TestCleanText:
    def test_removes_see_more(self):
        assert clean_text("Great day at work.  #team \n \n \n …see more") == "Great day at work. #team"

    def test_removes_urls(self):
        text = "Read the full story: https://lnkd.in/gQ_zNge and lnkd.in/abc123 now."
        assert clean_text(text) == "Read the full story: and now."

    def test_removes_invisible_chars(self):
        assert clean_text("Hello world.‬​") == "Hello world."

    def test_collapses_whitespace(self):
        assert clean_text("  One.   Two.\n\nThree.  ") == "One. Two. Three."

    def test_keeps_see_more_inside_text(self):
        assert clean_text("I want to see more women in tech.") == "I want to see more women in tech."


class TestIsTranslated:
    def test_detects_see_translation(self):
        assert is_translated("שלום לכולם #hr \n \n    See translation")

    def test_english_post(self):
        assert not is_translated("Hello everyone. #hr")


class TestEndsCleanly:
    @pytest.mark.parametrize(
        "text",
        [
            "It was a great day.",
            "Are you ready?",
            "Let's go!",
            "And then… nothing…",
            'He said "never give up."',
            "He said “keep going”",
            "Thanks to the whole team (you know who you are)",
            "Proud of this team #leadership",
            "Proud of this team 🚀",
            "Love it ❤️",
            "Clap for them 👏🏽",
        ],
    )
    def test_clean_endings(self, text):
        assert ends_cleanly(text)

    @pytest.mark.parametrize(
        "text",
        [
            "This is the moment when we realised that the",
            "Read the full article here:",
            "Some lists end with a comma,",
            "Shoutout to Sara Eisen",
            "",
            "   ",
        ],
    )
    def test_truncated_endings(self, text):
        assert not ends_cleanly(text)


class TestDedupKey:
    def test_case_and_whitespace_insensitive(self):
        assert dedup_key("Hello   World.") == dedup_key(" hello world. ")


class TestSelectTopPosts:
    @pytest.fixture
    def posts(self):
        return pd.DataFrame(
            {
                "author": ["a", "a", "a", "b", "b", "c"],
                "output": ["a1", "a2", "a3", "b1", "b2", "c1"],
                "reactions": [100, 90, 80, 50, 40, 10],
                "comments": [0, 0, 0, 0, 0, 100],
            }
        )

    def test_sorted_by_engagement(self, posts):
        top = select_top_posts(posts, n_posts=3, max_per_author=10)
        assert top["output"].tolist() == ["c1", "a1", "a2"]

    def test_author_cap(self, posts):
        top = select_top_posts(posts, n_posts=4, max_per_author=1)
        assert top["output"].tolist() == ["c1", "a1", "b1"]

    def test_cap_backfills_with_other_authors(self, posts):
        top = select_top_posts(posts, n_posts=5, max_per_author=2)
        assert top["output"].tolist() == ["c1", "a1", "a2", "b1", "b2"]
        assert top["author"].value_counts().max() == 2

    def test_does_not_add_engagement_column(self, posts):
        assert list(select_top_posts(posts, 2, 2).columns) == list(posts.columns)
