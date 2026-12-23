from src.text_utils import clean_text, encode_text


def test_clean_text_removes_html_and_punctuation():
    assert clean_text("<b>Great</b> movie!!!") == "great movie"


def test_encode_text_pads_to_maxlen():
    encoded = encode_text("great unknownword", {"great": 10}, maxlen=6, vocab_size=100)
    assert len(encoded) == 6
    assert encoded[-2] == 13
