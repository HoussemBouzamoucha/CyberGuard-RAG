from pathlib import Path

from cyberguard_rag.ingestion.toc import document_title, extract_toc, render_toc_chunks

PLAIN_PAGE = """Access Control Policy
Table of Contents
Table of Contents..................................................... ..............1
Purpose............................................................... ..............1
Access Control System................................................. ............. 1
Authorization......................................................... ..............2
PURPOSE
This policy defines the control requirements surrounding the management of access to
information on Company X computer and communications systems. It applies to all staff.
"""

NUMBERED_PAGE = """Security Incident Response
Table of Contents
1
Introduction.......................................................... ..............1
2.1
IOC Staff Process Flowchart........................................... ..............2
4.10 Initiate BU/FU Customer Notification............................. .............21
Appendix A: Trojan Port List.......................................... .............27
2/6/2012 07:09:00 PM
i
"""


def test_plain_toc_removed_and_body_kept():
    pages, toc = extract_toc([PLAIN_PAGE, "Page two text."])

    assert [(e.number, e.title, e.page) for e in toc.entries] == [
        (None, "Purpose", "1"),
        (None, "Access Control System", "1"),
        (None, "Authorization", "2"),
    ]
    assert toc.pdf_pages == [1]
    assert "....." not in pages[0]
    assert "Table of Contents" not in pages[0]
    assert "This policy defines the control requirements" in pages[0]
    assert pages[1] == "Page two text."


def test_numbered_toc_and_toc_only_page_emptied():
    pages, toc = extract_toc(["Cover page", NUMBERED_PAGE])

    assert [(e.number, e.title, e.page) for e in toc.entries] == [
        ("1", "Introduction", "1"),
        ("2.1", "IOC Staff Process Flowchart", "2"),
        ("4.10", "Initiate BU/FU Customer Notification", "21"),
        (None, "Appendix A: Trojan Port List", "27"),
    ]
    assert toc.pdf_pages == [2]
    assert pages == ["Cover page", ""]


def test_page_without_toc_untouched():
    text = "Step 1\nRun the scan.\n12\n"
    pages, toc = extract_toc([text])
    assert pages == [text]
    assert not toc.entries


def test_render_splits_with_repeated_header():
    _, toc = extract_toc([NUMBERED_PAGE * 20])
    chunks = render_toc_chunks(toc, "Procedures", max_chars=400)

    assert len(chunks) > 1
    for part, chunk in enumerate(chunks, start=1):
        assert len(chunk) <= 400
        assert chunk.startswith(f"Table of Contents - Procedures (part {part}/{len(chunks)})")
        assert "| No. | Section | Page |" in chunk
    rows = sum(chunk.count("\n| ") - 1 for chunk in chunks)
    assert rows == len(toc.entries)


def test_render_plain_table():
    _, toc = extract_toc([PLAIN_PAGE])
    [chunk] = render_toc_chunks(toc, "Access Control Policy", max_chars=1500)
    assert chunk.splitlines() == [
        "Table of Contents - Access Control Policy",
        "| Section | Page |",
        "|---|---|",
        "| Purpose | 1 |",
        "| Access Control System | 1 |",
        "| Authorization | 2 |",
    ]


def test_document_title():
    assert document_title(Path("a/access-control-policy.pdf")) == "Access Control Policy"
