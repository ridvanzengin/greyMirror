from app.text import SentenceSplitter, clean_for_speech


def stream(text: str, step: int = 3) -> list[str]:
    s, out = SentenceSplitter(), []
    for i in range(0, len(text), step):
        out += s.feed(text[i:i + step])
    if rest := s.flush():
        out.append(rest)
    return out


def test_splits_streamed_sentences():
    assert stream("Hello there, friend. How are you doing today? I'm great!") == [
        "Hello there, friend.", "How are you doing today?", "I'm great!"]


def test_does_not_split_on_abbreviations():
    assert stream("I talked to Dr. Smith about it yesterday. He agreed.") == [
        "I talked to Dr. Smith about it yesterday.", "He agreed."]


def test_merges_very_short_sentences_forward():
    assert stream("Oh. That is a really good question.") == ["Oh. That is a really good question."]


def test_sentence_emitted_before_stream_ends():
    s = SentenceSplitter()
    assert s.feed("This is the first sentence. And the sec") == ["This is the first sentence."]
    assert s.flush() == "And the sec"


def test_paragraph_break_ends_sentence():
    assert stream("First idea without a period\n\nSecond idea here.") == [
        "First idea without a period", "Second idea here."]


def test_clean_for_speech_strips_markdown_and_emoji():
    assert clean_for_speech("**Honestly**, it's *great* 😊 — see [docs](http://x).") == \
        "Honestly, it's great — see docs."
    assert clean_for_speech("- first\n- second") == "first second"


def test_long_sentence_is_cut_at_clause_break():
    text = ("You're Ridvan, and you're building an app that lets people have AI-powered video calls, "
            "like having a smart chat buddy in a call. Got it?")
    parts = stream(text)
    assert parts[0] == "You're Ridvan, and you're building an app that lets people have AI-powered video calls,"
    assert "".join(parts).replace(" ", "") == text.replace(" ", "")


def test_em_dash_is_a_clause_break_but_hyphens_in_words_are_not():
    parts = stream("That's such a cool idea—video calls with an AI that feels real-time and natural to everyone involved in them.")
    assert parts[0] == "That's such a cool idea—"


def test_first_piece_is_cut_earlier_than_later_ones():
    text = ("Honestly, the best onboarding I have seen was tiny, it asked one question and then got out "
            "of the way, and people loved it, because it respected their time and felt personal.")
    parts = stream(text)
    assert parts[0] == "Honestly, the best onboarding I have seen was tiny,"
    assert all(len(p) <= 100 for p in parts[1:])
