import re
from pathlib import Path
from typing import Dict, List

from bs4 import BeautifulSoup, Tag, NavigableString

from add_metadata_to_book import add_metadata_to_book
from chunking import dump_chunks_jsonl
from utils.format_text import clean_text


BOOK_H1_RE = re.compile(r'Book\s+(\d+)\s+(.+)', re.IGNORECASE)


def parse_books_by_h1(html: str, metadata: Dict[str, str]) -> List[Dict]:
    soup = BeautifulSoup(html, "html.parser")
    results = []

    h1s = soup.find_all("h1")
    for i, h1 in enumerate(h1s):
        # identify the next h1 (end marker)
        next_h1 = h1s[i+1] if i + 1 < len(h1s) else None

        # gather nodes after this h1 until (but not including) the next h1
        section_holder = soup.new_tag("div")
        node = h1.next_sibling

        # fast path: siblings until next h1 sibling
        while node is not None and node != next_h1:
            # If we encounter an <h1> that is not the expected next_h1 (nested),
            # treat it as a boundary as well.
            if isinstance(node, Tag) and node.name == "h1":
                break
            # append a copy of the node into our holder
            section_holder.append(node if isinstance(
                node, NavigableString) else node.extract())
            node = h1.next_sibling  # after extract(), h1.next_sibling changes

        # fallback: if nothing captured (unusual nesting), walk via next_elements
        if not section_holder.contents and next_h1:
            section_holder = soup.new_tag("div")
            node = h1.next_element
            # advance until we actually pass the h1 tag
            while node and node is h1:
                node = node.next_element
            while node and node is not next_h1:
                if isinstance(node, Tag) and node.name == "h1":
                    break
                # Only add top-level tags/strings (avoid duplicating descendants)
                if isinstance(node, (Tag, NavigableString)) and node.parent is not None:
                    # clone by converting to string and re-parsing minimalistically
                    frag = BeautifulSoup(str(node), "html.parser")
                    for child in frag.contents:
                        section_holder.append(child)
                node = node.next_element

        # book metadata from h1 text
        h1_text = " ".join(h1.get_text(" ", strip=True).split())
        m = BOOK_H1_RE.search(h1_text)
        book_section_num, book_section_title = None, h1_text
        if m:
            book_section_num = int(m.group(1))
            # The rest after the number is often the title (e.g., "Genesis")
            # Many editions add extra spaces/dots, so normalize:
            book_section_title = re.sub(r'\s+', ' ', m.group(2)).strip()

        section_section_html = str(section_holder)
        section_section_text = section_holder.get_text(" ", strip=True)
        clean_section_text = clean_text(section_section_text)

        results.append({
            "book_title": metadata["title"],
            "book_author": metadata["author"],

            "book_section": h1_text,
            "book_section_number": book_section_num,
            "book_section_title": book_section_title,
            "section_html": section_section_html,
            "section_text": clean_section_text
        })
    return results


if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    TITLE = "The Bible"
    AUTHOR = "Douay-Rheims"
    OUT_DIR = PROJECT_ROOT / "chunks" / TITLE

    html = open(
        f"{PROJECT_ROOT}/data_raw/pg8300-h/pg8300-images.html").read()

    metadata = {
        "title": TITLE,
        "author": AUTHOR
    }
    book = parse_books_by_h1(html, metadata)

    book_with_metadata = add_metadata_to_book(
        book, metadata, {"section_summary": True})

    written_files = dump_chunks_jsonl(
        book_items=book_with_metadata, out_dir=OUT_DIR)
