from app.ingestion.chunker import chunk_document, generate_chunk_id, split_sections, window_lines
from app.ingestion.loader import SourceDocument

DOC = """# Title
## 1. Parent
### 1.1 Child
Child body line.
```bash
# not a heading, this is a shell comment
echo hi
```
## 2. Other
Other body.
"""


def test_headings_inside_code_fences_are_not_split():
    sections = split_sections(DOC)
    child = [body for path, body in sections if path[-1] == "1.1 Child"][0]
    assert "# not a heading" in child
    assert len(sections) == 2


def test_breadcrumb_keeps_every_parent_heading():
    paths = [" > ".join(p) for p, _ in split_sections(DOC)]
    assert paths[0] == "Title > 1. Parent > 1.1 Child"
    assert paths[1] == "Title > 2. Other"


def test_section_number_is_extracted():
    chunks = chunk_document(SourceDocument("d.md", DOC, "markdown"))
    assert [c.section_number for c in chunks] == ["1.1", "2"]


def test_ids_are_deterministic_and_change_with_content():
    a = generate_chunk_id("d.md", "S", 1, "text")
    assert a == generate_chunk_id("d.md", "S", 1, "text") and len(a) == 12
    assert a != generate_chunk_id("d.md", "S", 1, "text changed at the end")


def test_long_sections_split_on_whole_lines_with_overlap():
    body = "\n".join(f"- rule number {i} says something important." for i in range(60))
    parts = window_lines(body, max_chars=400)
    assert len(parts) > 1
    assert all(len(p) <= 400 for p in parts)
    every_line = set(body.splitlines())
    assert all(set(p.splitlines()) <= every_line for p in parts)          # no line was cut
    assert parts[0].splitlines()[-1] in parts[1].splitlines()              # overlap carried


def test_real_corpus(chunks):
    assert len(chunks) >= 25
    assert len({c["chunk_id"] for c in chunks}) == len(chunks)
    assert all(c["content"].strip() for c in chunks)
