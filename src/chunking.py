# src/chunker.py
import json
import re
from pathlib import Path
from typing import List, Dict, Tuple

# Detect verse refs like "50:20." / "50:20 —" / "50:20"
VERSE_RE = re.compile(r'(\b\d+:\d+\b)\s*(?:[.\u2014—:])?\s*')
# Sentence-ish split for long verses (keeps punctuation)
SENT_SPLIT = re.compile(r'(?<=[\.\!\?\:\;])\s+')


def split_verses(section_text: str) -> List[Tuple[str, str]]:
    """
    Split a section's plain text into (verse_ref, verse_text) pairs.
    Assumes section_text already has whitespace normalized (use your clean_text()).
    """
    parts = VERSE_RE.split(section_text)
    verses: List[Tuple[str, str]] = []
    # parts = [pre, ref1, post1, ref2, post2, ...]
    for i in range(1, len(parts), 2):
        ref = parts[i]
        content = parts[i+1] if i + 1 < len(parts) else ""
        verses.append((ref, content.strip()))
    return verses


def split_long_verse(verse_text: str, max_verse_len: int) -> List[str]:
    """
    For verses longer than max_verse_len, split by sentences while keeping
    reasonable segment sizes. Falls back to hard char windows if needed.
    """
    if len(verse_text) <= max_verse_len:
        return [verse_text]

    # Try sentence-based
    sentences = SENT_SPLIT.split(verse_text)
    chunks: List[str] = []
    buf = ""
    for s in sentences:
        s = s.strip()
        if not s:
            continue
        # +1 for the space that will be added on join
        if len(buf) + len(s) + (1 if buf else 0) <= max_verse_len:
            buf = f"{buf} {s}".strip() if buf else s
        else:
            if buf:
                chunks.append(buf)
            buf = s
    if buf:
        chunks.append(buf)

    # If we still have mega segments, do a last-resort hard wrap
    hard_wrapped: List[str] = []
    for c in chunks:
        if len(c) <= max_verse_len:
            hard_wrapped.append(c)
        else:
            start = 0
            while start < len(c):
                end = min(start + max_verse_len, len(c))
                # try to snap back to whitespace to avoid mid-word cut
                snap = c.rfind(" ", start, end)
                if snap != -1 and snap > start + int(0.6 * max_verse_len):
                    end = snap
                hard_wrapped.append(c[start:end].strip())
                start = end
    return hard_wrapped


def chunk_section_text(
    section_text: str,
    target_chars: int = 400,
    max_verse_len: int = 300,
    min_chunk_chars: int = 280,
    max_chunk_chars: int = 520,
    overlap_chars: int = 80,
) -> List[Dict]:
    """
    Build chunks ~target_chars, aligned to verse boundaries when possible.
    - Never cut a verse unless it exceeds max_verse_len (then split by sentences).
    - Overlap primarily by repeating the last short verse; otherwise include a tail overlap.
    Returns a list of dicts: {text, verse_start, verse_end, char_len, overlap_note}
    """

    verses = split_verses(section_text)

    # Expand verses into "units": either whole verse, or pieces of a long verse
    units: List[Dict] = []  # {ref, text, part_idx, part_total}
    for ref, vtext in verses:
        parts = split_long_verse(vtext, max_verse_len)
        if len(parts) == 1:
            units.append(
                {"ref": ref, "text": parts[0].strip(), "part_idx": None, "part_total": None})
        else:
            for idx, piece in enumerate(parts, start=1):
                units.append({"ref": ref, "text": piece.strip(),
                             "part_idx": idx, "part_total": len(parts)})

    chunks: List[Dict] = []
    i = 0
    while i < len(units):
        # start new chunk
        current: List[Dict] = []
        current_len = 0

        # If we can, bring forward overlap from previous chunk
        if chunks:
            prev = chunks[-1]
            prev_tail_unit = prev["_last_unit"]
            # Prefer repeating the last short unit (likely a short verse)
            if prev_tail_unit and len(prev_tail_unit["text"]) <= 150:
                current.append({"ref": prev_tail_unit["ref"], "text": prev_tail_unit["text"],
                               "part_idx": prev_tail_unit["part_idx"], "part_total": prev_tail_unit["part_total"], "_overlap": True})
                current_len += len(prev_tail_unit["text"]) + 1
            else:
                # Otherwise, take a small tail slice for continuity (marked as synthetic overlap)
                tail = prev["text"][-overlap_chars:].strip()
                if tail:
                    current.append({"ref": prev_tail_unit["ref"], "text": tail, "part_idx": prev_tail_unit["part_idx"],
                                   "part_total": prev_tail_unit["part_total"], "_overlap_tail": True})
                    current_len += len(tail) + 1

        # Fill with units until we reach target (within bounds)
        j = i
        while j < len(units):
            candidate_len = current_len + \
                (1 if current_len else 0) + len(units[j]["text"])
            if candidate_len <= max_chunk_chars:
                current.append(units[j])
                current_len = candidate_len
                j += 1
                # if we've reached a comfortable size, consider ending
                if current_len >= min_chunk_chars and current_len >= target_chars:
                    break
            else:
                # Too big: if we haven't met min size, still break to avoid overshoot
                if current_len >= min_chunk_chars:
                    break
                else:
                    # Force-add one unit anyway to guarantee progress
                    current.append(units[j])
                    current_len += len(units[j]["text"]) + \
                        (1 if current_len else 0)
                    j += 1
                    break

        # Build chunk text and metadata
        # Identify first/last real units (ignore synthetic overlap tails for verse_start)
        real_units = [u for u in current if not u.get("_overlap_tail")]
        verse_refs = [u["ref"] for u in real_units if not u.get("_overlap")]
        verse_start = verse_refs[0] if verse_refs else (
            units[i]["ref"] if i < len(units) else None)
        verse_end = verse_refs[-1] if verse_refs else verse_start

        text = " ".join(u["text"] for u in current).strip()
        last_unit = current[-1] if current else None

        chunks.append({
            "text": text,
            "char_len": len(text),
            "verse_start": verse_start,
            "verse_end": verse_end,
            "num_units": len(current),
            "overlap_note": "prepended last short verse" if any(u.get("_overlap") for u in current) else ("prepended tail overlap" if any(u.get("_overlap_tail") for u in current) else None),
            "_last_unit": last_unit,  # internal helper for next overlap step
        })

        # Advance pointer: skip the units we actually consumed (excluding synthetic overlap tails)
        consumed = 0
        for u in current:
            if not u.get("_overlap") and not u.get("_overlap_tail"):
                consumed += 1
        i += consumed

    # Strip internal helper keys
    for ch in chunks:
        ch.pop("_last_unit", None)

    return chunks


def dump_chunks_jsonl(book_items: List[Dict], out_dir: Path) -> List[Path]:
    """
    For each 'book item' (your chapter entry), chunk its section_text and
    write a JSONL file under /chunks for human validation.
    One JSONL per input item for simplicity.
    """

    out_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []

    for idx, item in enumerate(book_items, start=1):
        book_title = item.get("book_title") or item.get(
            "book_h1_text") or f"item_{idx}"
        safe_title = re.sub(r'[^a-z0-9]+', '_', book_title.lower()).strip('_')
        book_number = item.get("book_number", idx) or idx
        fname = f"{book_number:02d}_{safe_title}.jsonl"
        fpath = out_dir / fname

        chunks = chunk_section_text(item["section_text"])
        # enrich with metadata
        enriched = []
        for n, ch in enumerate(chunks, start=1):
            enriched.append({
                "chunk_id": n,
                "book_title": item.get("book_title"),
                "book_author": item.get("book_author"),

                "book_section": item.get("book_section"),
                "book_section_number": item.get("book_section_number"),
                "book_section_title": item.get("book_section_title"),
                "section_summary": item.get("section_summary", ""),
                "verse_start": ch["verse_start"],
                "verse_end": ch["verse_end"],
                "char_len": ch["char_len"],
                "text": ch["text"],
                "overlap_note": ch["overlap_note"],
            })

        with fpath.open("w", encoding="utf-8") as f:
            for row in enriched:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        written.append(fpath)

    return written
