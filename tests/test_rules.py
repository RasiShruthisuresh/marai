from marai import detect, redact, Redactor


def types(text):
    return sorted({e.type for e in detect(text)})


def test_email():
    ents = detect("ping me at a.b_c@example.co.in please")
    assert any(e.type == "EMAIL" and e.text == "a.b_c@example.co.in" for e in ents)


def test_phone_western_and_eastern():
    assert "PHONE" in types("call +44 7700 900123")
    assert "PHONE" in types("\u0631\u0642\u0645\u064a \u0660\u0665\u0665\u0661\u0662\u0663\u0664\u0665\u0666\u0667")


def test_aadhaar_is_id_not_phone():
    ents = detect("Aadhaar 1234 5678 9012")
    ids = [e for e in ents if e.text.strip() == "1234 5678 9012"]
    assert ids and ids[0].type == "ID" and ids[0].detail == "aadhaar"


def test_emirates_id():
    ents = detect("ID 784-1990-1234567-1")
    assert any(e.type == "ID" and e.detail == "emirates_id" for e in ents)


def test_redact_label():
    out = redact("mail x@y.com or 98765 43210")
    assert "[EMAIL]" in out and "[PHONE]" in out
    assert "x@y.com" not in out


def test_redact_block_and_hash():
    assert "\u2588" in redact("x@y.com", mask="block")
    assert "<EMAIL_" in redact("x@y.com", mask="hash")


def test_no_false_positive_plain_text():
    assert detect("hello world, this is a normal sentence") == []
