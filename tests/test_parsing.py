import pytest

from madlab.parsing import answers_match, extract_answer


@pytest.mark.parametrize(
    "text, expected",
    [
        ("so the total is\n#### 1,234", "1234"),
        ("#### $5.50", "5.5"),
        ("The change is negative.\n#### -17", "-17"),
        ("#### −3", "-3"),  # unicode minus
        ("We get \\boxed{42}.", "42"),
        ("We get \\boxed{\\frac{3}{4}}", "0.75"),
        ("#### 3/4", "0.75"),
        ("#### 12.", "12"),
        ("#### 45%", "45"),
        ("#### 18 dollars", "18"),
        ("first #### 10\nwait, recheck\n#### 12", "12"),  # several #### -> last
        ("#### <number>\nthe answer is 7", "7"),  # last #### has no number -> fallbacks
        ("I bought 3 apples and 4 pears, so 7 fruit.", "7"),  # last number fallback
        ("\\boxed{5} but actually #### 6", "6"),  # #### beats \boxed
        ("#### 391.0", "391"),
        ("#### 2,000,000.25", "2000000.25"),
        ("no numbers here at all", None),
        ("", None),
        ("####", None),
    ],
)
def test_extract_numeric(text, expected):
    assert extract_answer(text, "numeric") == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Reasoning...\nAnswer: (C)", "C"),
        ("Reasoning...\nAnswer: C", "C"),
        ("answer: c", "C"),
        ("**Answer:** J", "J"),
        ("**Answer: (B)**", "B"),
        ("Answer: A\n...on reflection...\nAnswer: D", "D"),  # last one wins
        ("Option (B) is wrong, option (E) is right.", "E"),  # fallback: last (X)
        ("Answer: (I)", "I"),
        ("Answer: K", None),  # out of range
        ("The capital of France is Paris.", None),  # junk
        ("", None),
        ("\\boxed{G}", "G"),
    ],
)
def test_extract_mc(text, expected):
    assert extract_answer(text, "mc") == expected


def test_never_raises_on_junk():
    for junk in ["}}}{{{\\boxed{", "#### ####", "\x00\x01", "1/0", "#### 1/0", "9" * 400, None]:
        extract_answer(junk, "numeric")
        extract_answer(junk, "mc")


@pytest.mark.parametrize(
    "pred, gold, ok",
    [
        ("391", "391.0", True),
        ("391.00001", "391.0", True),
        ("392", "391.0", False),
        ("-5", "-5.0", True),
        ("0.75", "0.75", True),
        ("1234", "1,234", True),
        ("1000000.5", "1000000", True),  # within 1e-4 relative
        (None, "3", False),
    ],
)
def test_match_numeric(pred, gold, ok):
    assert answers_match(pred, gold, "numeric") is ok


def test_match_mc():
    assert answers_match("C", "C", "mc")
    assert answers_match("c", "C", "mc")
    assert not answers_match("B", "C", "mc")
    assert not answers_match(None, "C", "mc")
