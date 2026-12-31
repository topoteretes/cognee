from unittest.mock import AsyncMock, patch

import pytest

from cognee.infrastructure.llm.LLMGateway import LLMGateway
from cognee.tasks.presort.detect_pii import (
    PiiAssessment,
    PiiCategoryAssessment,
    detect_pii,
    iban_valid,
    luhn_valid,
    redact,
    scan_content,
    scan_filename,
)
from cognee.tasks.presort.models import FileRecord


def _text_record(tmp_path, name: str, text: str) -> FileRecord:
    path = tmp_path / name
    path.write_text(text)
    return FileRecord(
        path=str(path), name=name, extension=name.rsplit(".", 1)[-1], is_text=True, size_bytes=1
    )


def test_luhn():
    assert luhn_valid("4111111111111111")  # classic Visa test number
    assert not luhn_valid("4111111111111112")
    assert not luhn_valid("1234")  # too short


def test_iban():
    assert iban_valid("DE89370400440532013000")
    assert not iban_valid("DE89370400440532013001")
    # Paper format: groups of four separated by spaces, as IBANs are printed.
    assert iban_valid("DE89 3704 0044 0532 0130 00")
    assert not iban_valid("DE89 3704 0044 0532 0130 01")
    assert not iban_valid("")
    assert not iban_valid("DE89")


@pytest.mark.parametrize(
    "text",
    [
        "IBAN: DE89 3704 0044 0532 0130 00.",
        "IBAN: GB29 NWBK 6016 1331 9268 19.",
        "IBAN: NO93 8601 1117 947.",  # 15 characters, the shortest IBAN
        "IBAN: MT84 MALT 0110 0001 2345 MTLC AST0 01S.",  # 31 characters
        # A short word after a paper-format IBAN whose length is a multiple
        # of four must not be swallowed into the candidate.
        "Pay BE68 5390 0754 7034 EUR please.",
        # Lowercase IBANs are still PII, in either format.
        "IBAN: de89 3704 0044 0532 0130 00.",
        "IBAN: de89370400440532013000.",
        "IBAN: gb29 nwbk 6016 1331 9268 19.",
    ],
)
def test_content_detects_paper_format_iban(text):
    record = FileRecord(path="/x/notes.txt", name="notes.txt", is_text=True)
    findings = scan_content(record, text)
    assert [finding.category for finding in findings] == ["bank_account"]


def test_paper_format_iban_does_not_swallow_trailing_word():
    record = FileRecord(path="/x/notes.txt", name="notes.txt", is_text=True)
    findings = scan_content(record, "Pay BE68 5390 0754 7034 EUR please.")
    assert [finding.category for finding in findings] == ["bank_account"]
    # Sample ends at the IBAN's last group, not at the currency code.
    assert findings[0].redacted_sample == "BE***34"


@pytest.mark.parametrize(
    "text",
    [
        # Mod-97-valid but below the 15-character IBAN minimum.
        "Ref XX20 1111 2222.",
        "Ref XX20 1111 2222 3.",
        "Ref XX20 1111 2222 33.",
    ],
)
def test_content_ignores_too_short_spaced_iban(text):
    record = FileRecord(path="/x/notes.txt", name="notes.txt", is_text=True)
    findings = scan_content(record, text)
    assert "bank_account" not in [finding.category for finding in findings]


def test_redact_email_and_generic():
    assert redact("jane.doe@example.com") == "j***@example.com"
    assert redact("4111111111111111") == "41***11"
    assert redact("ab") == "***"


def test_filename_hints():
    record = FileRecord(path="/x/Passport-Scan (1).pdf", name="Passport-Scan (1).pdf")
    findings = scan_filename(record)
    assert any(f.category == "identity_document" and f.severity == "high" for f in findings)

    boring = FileRecord(path="/x/holiday.jpg", name="holiday.jpg")
    assert scan_filename(boring) == []


def test_content_regexes():
    record = FileRecord(path="/x/notes.txt", name="notes.txt", is_text=True)
    text = (
        "Reach me at jane.doe@example.com or +1 555 123 4567.\n"
        "IBAN: DE89370400440532013000. SSN 123-45-6789.\n"
        "Card: 4111 1111 1111 1111. Token: sk-abcdefabcdefabcdef123456\n"
        "Invalid card: 4111 1111 1111 1112."
    )
    findings = scan_content(record, text)
    categories = {finding.category for finding in findings}
    assert categories == {
        "email_address",
        "phone_number",
        "bank_account",
        "government_id_number",
        "payment_card",
        "credential",
    }
    for finding in findings:
        if finding.redacted_sample:
            assert "jane.doe@example.com" not in finding.redacted_sample
            assert "4111 1111 1111 1111" not in finding.redacted_sample


@pytest.mark.asyncio
async def test_detect_pii_deterministic(tmp_path):
    record = _text_record(tmp_path, "notes.txt", "email me: ada@example.com")
    clean = _text_record(tmp_path, "clean.txt", "nothing personal here")

    findings = await detect_pii([record, clean])

    assert {finding.path for finding in findings} == {record.path}
    assert findings[0].category == "email_address"


@pytest.mark.asyncio
async def test_detect_pii_reads_utf16_file(tmp_path):
    """Regression for #6563: a UTF-16 (BOM) text file's PII was silently skipped.

    scan_folder rejected it as binary on its null bytes, and even forced text the
    sample was decoded as UTF-8, so the regexes saw ``j\x00a\x00n\x00e``. The file
    must now report the email it holds, just like its UTF-8 twin.
    """
    path = tmp_path / "contact_utf16.txt"
    path.write_text("Contact: jane.doe@example.com\n", encoding="utf-16")
    record = FileRecord(path=str(path), name=path.name, extension="txt", is_text=True, size_bytes=1)

    findings = await detect_pii([record])

    assert {finding.category for finding in findings} == {"email_address"}


@pytest.mark.asyncio
async def test_detect_pii_bom_prefixed_binary_finds_no_pii(tmp_path):
    """A binary blob starting with a BOM is admitted as text (is_text_content
    checks the BOM first), so detect_pii reads it. Decoded by its BOM it is
    non-text bytes, and the regexes find no PII — the exposure the new is_text
    path opens is empty. Pins what the reviewer confirmed by sampling.
    """
    path = tmp_path / "blob.bin"
    # UTF-16 LE BOM followed by null-laden control bytes: valid to decode, but
    # no email/phone/SSN/card/IBAN pattern survives.
    path.write_bytes(b"\xff\xfe" + bytes([0x01, 0x00, 0x02, 0x00, 0x03, 0x00]) * 512)
    record = FileRecord(path=str(path), name=path.name, extension="bin", is_text=True, size_bytes=1)

    findings = await detect_pii([record])

    assert findings == []


@pytest.mark.asyncio
async def test_detect_pii_llm_layer(tmp_path):
    record = _text_record(tmp_path, "medical_notes.txt", "patient history follows")

    assessment = PiiAssessment(
        contains_personal_data=True,
        categories=[
            PiiCategoryAssessment(
                category="medical_document", severity="high", rationale="contains a diagnosis"
            )
        ],
    )
    with patch.object(
        LLMGateway,
        "acreate_structured_output",
        new=AsyncMock(return_value=assessment),
    ) as llm_mock:
        findings = await detect_pii([record], use_llm=True)

    llm_mock.assert_awaited_once()
    llm_findings = [finding for finding in findings if finding.source == "llm"]
    assert len(llm_findings) == 1
    assert llm_findings[0].category == "medical_document"


@pytest.mark.asyncio
async def test_llm_not_called_without_flag_or_findings(tmp_path):
    clean = _text_record(tmp_path, "clean.txt", "nothing personal here")
    with patch.object(LLMGateway, "acreate_structured_output", new=AsyncMock()) as llm_mock:
        await detect_pii([clean], use_llm=True)  # no deterministic findings -> no LLM call
        await detect_pii([clean], use_llm=False)
    llm_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_llm_failure_is_swallowed(tmp_path):
    record = _text_record(tmp_path, "cv.txt", "resume of Ada, ada@example.com")
    with patch.object(
        LLMGateway,
        "acreate_structured_output",
        new=AsyncMock(side_effect=RuntimeError("no llm")),
    ):
        findings = await detect_pii([record], use_llm=True)
    # Deterministic findings survive; the failure lands in record warnings.
    assert any(finding.source in ("filename", "content") for finding in findings)
    assert any("LLM PII assessment failed" in warning for warning in record.warnings)
