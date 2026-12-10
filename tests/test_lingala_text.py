import unicodedata

import pytest

from lingala_tts.lingala_text import (
    MODEL_CHARS,
    NormalizerConfig,
    digits_to_words,
    has_tone_marks,
    looks_french,
    normalize,
    normalize_for_asr,
    normalize_tones,
    number_to_words,
    respell_french,
    strip_bible_refs,
)


@pytest.mark.parametrize(
    "n,expected",
    [
        (0, "zelo"),
        (1, "moko"),
        (5, "mitano"),
        (9, "libwa"),
        (10, "zomi"),
        (11, "zomi na moko"),
        (20, "ntuku mibale"),
        (23, "ntuku mibale na misato"),
        (99, "ntuku libwa na libwa"),
        (100, "nkama moko"),
        (105, "nkama moko na mitano"),
        (250, "nkama mibale na ntuku mitano"),
        (1000, "nkoto moko"),
        (2026, "nkoto mibale na ntuku mibale na motoba"),
        (15000, "nkoto zomi na mitano"),
        (1_000_000, "milio moko"),
    ],
)
def test_number_to_words(n, expected):
    assert number_to_words(n) == expected


def test_negative_rejected():
    with pytest.raises(ValueError):
        number_to_words(-1)


def test_digits_to_words():
    assert digits_to_words("081") == "zelo mwambe moko"


def test_nfc_and_lowercase():
    decomposed = "MBOTE É"  # E + combining acute
    out = normalize(decomposed)
    assert out == unicodedata.normalize("NFC", "mbote é")


def test_keeps_acute_tones():
    assert normalize("Mbɔ́tɛ́ na yó") == unicodedata.normalize("NFC", "mbɔ́tɛ́ na yó")
    assert has_tone_marks(normalize("nayébi"))


def test_circumflex_and_caron_map_to_acute():
    assert normalize_tones("mâ") == "má"
    assert normalize_tones("mǎ") == "má"
    out = normalize("ɛ̂")
    assert unicodedata.normalize("NFD", out) == "ɛ́"


def test_strip_tones():
    assert normalize_tones("mbɔ́tɛ́", mode="strip") == "mbɔtɛ"


def test_uppercase_open_vowels():
    assert normalize("ƐƆ") == "ɛɔ"


def test_numbers_in_sentence():
    assert normalize("Nazali na bana 3.") == "nazali na bana misato."
    assert normalize("Ntalo ezali 1500 FC") == "ntalo ezali nkoto moko na nkama mitano falanga"
    assert normalize("Ezali 1 500 FC") == "ezali nkoto moko na nkama mitano falanga"


def test_time_expression():
    assert normalize("Tokokutana na 8h30") == "tokokutana na ngonga mwambe na ndambo"
    assert normalize("ngonga 7:15") == "ngonga nsambo na miniti zomi na mitano"


def test_phone_number_read_digit_by_digit():
    out = normalize("Nimero na ngai 0812345678")
    assert out.startswith("nimero na ngai zelo mwambe moko mibale")


def test_currency_and_percent():
    assert normalize("$20") == "ntuku mibale dolare"
    assert normalize("50%") == "ntuku mitano pursa"


def test_half_decimal():
    assert normalize("kilo 2,5") == "kilo mibale na ndambo"


def test_strip_bible_references():
    s = "Pamba te Nzambe alingaki mokili boye (Yoane 3:16)."
    assert "3" not in normalize(s, source="bible")
    assert "yoane" not in normalize(s, source="bible")
    assert strip_bible_refs("16 Pamba te Nzambe").strip() == "Pamba te Nzambe"
    assert "13" not in strip_bible_refs("Tala 1 Bakolinti 13:4-7 mpo na yango.")


def test_bible_stripping_off_by_default():
    # A conversational sentence that starts with a number keeps it
    assert normalize("3 bato bayei") == "misato bato bayei"


def test_inline_verse_numbers():
    s = "Nkolo azali mobateli na ngai. 2 Akolalisa ngai na matiti."
    assert normalize(s, source="bible") == "nkolo azali mobateli na ngai. akolalisa ngai na matiti."


def test_loanword_lexicon():
    assert normalize("Merci mingi") == "mɛrsi mingi"
    assert normalize("Nakei na bureau") == "nakei na biro"


def test_loanword_rules():
    assert looks_french("boutique") is True
    assert looks_french("mbote") is False
    assert respell_french("quartier") == "kartier"
    assert respell_french("cadeau") == "kado"
    assert normalize("Nazali na quartier") == "nazali na kartier"


def test_loanwords_keep_mode():
    cfg = NormalizerConfig(loanwords="keep")
    # lexicon still applies, unknown French words are untouched (minus OOV chars)
    assert normalize("quartier", cfg) == "quartier".replace("q", "")


def test_lingala_words_untouched():
    s = "mbote, ozali malamu? nazali malamu, matondi."
    assert normalize(s) == s


def test_output_in_model_vocab():
    s = "« Bonjour ! » Ça va ? Ntalo ezali 2 000 FC — œuvre [x] #tag 😀"
    out = normalize(s)
    for ch in unicodedata.normalize("NFD", out):
        assert ch in MODEL_CHARS, repr(ch)


def test_punctuation_cleanup():
    assert normalize("Mbote  ,  ozali malamu ??") == "mbote, ozali malamu?"


def test_normalize_for_asr():
    assert normalize_for_asr("Mbɔ́tɛ́, ozali malamu?") == "mbɔtɛ ozali malamu"


def test_idempotent():
    s = "Mbote! Ntalo ezali 1500 FC na 8h30, merci."
    once = normalize(s)
    assert normalize(once) == once
