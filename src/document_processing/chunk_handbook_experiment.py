
import re
import json
from pathlib import Path


# -----------------------------------------
# PATHS AND SETTINGS
# -----------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR / "data" / "processed" / "employee_handbook.txt"
)

OUTPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "handbook_chunks_section_experiment.json"
)

CHUNK_SIZE = 500


# -----------------------------------------
# SPLIT DOCUMENT INTO PAGES
# -----------------------------------------

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    text = file.read()

page_matches = re.findall(
    r"--- Page (\d+) ---\s*(.*?)(?=--- Page \d+ ---|\Z)",
    text,
    flags=re.DOTALL
)


# -----------------------------------------
# SENTENCE SPLITTING
# -----------------------------------------

def split_into_sentences(paragraph):

    return [
        sentence.strip()
        for sentence in re.split(
            r"(?<=[.!?])\s+",
            paragraph.strip()
        )
        if sentence.strip()
    ]


# -----------------------------------------
# SPLIT LONG SECTIONS
# -----------------------------------------

def split_section_into_chunks(section, page_number):

    heading = section["heading"]
    section_number = section["section_number"]

    paragraphs = section["paragraphs"]

    chunks = []
    current_sentences = []

    def save_chunk():

        if not current_sentences:
            return

        content = " ".join(current_sentences)

        chunks.append({
            "page": page_number,
            "section_number": section_number,
            "section_heading": heading,
            "text": f"{heading}. {content}"
        })

        current_sentences.clear()

    for paragraph in paragraphs:

        for sentence in split_into_sentences(paragraph):

            prefix = f"{heading}. "

            candidate = (
                prefix
                + " ".join(current_sentences + [sentence])
            )

            if current_sentences and len(candidate) > CHUNK_SIZE:
                save_chunk()

            # Handle an unusually long sentence.
            available_size = CHUNK_SIZE - len(prefix)

            if len(sentence) > available_size:

                words = sentence.split()
                current_part = ""

                for word in words:

                    candidate_part = (
                        current_part + " " + word
                    ).strip()

                    if (
                        current_part
                        and len(candidate_part) > available_size
                    ):
                        current_sentences.append(current_part)
                        save_chunk()
                        current_part = word

                    else:
                        current_part = candidate_part

                if current_part:
                    current_sentences.append(current_part)

            else:
                current_sentences.append(sentence)

    save_chunk()

    return chunks


# -----------------------------------------
# EXTRACT SECTIONS FROM EACH PAGE
# -----------------------------------------

all_chunks = []

for page_number, page_text in page_matches:

    page_number = int(page_number)

    lines = page_text.splitlines()

    # Remove repeated PDF page headers.
    lines = [
        line.strip()
        for line in lines
        if line.strip()
        and line.strip() != "WorkMate AI - Sample Employee Handbook"
        and not re.fullmatch(
            rf"Page {page_number}",
            line.strip()
        )
    ]

    sections = []
    current_section = None
    preamble_lines = []

    for line in lines:

        match = re.match(
            r"^(\d+)\.\s+(.+)$",
            line
        )

        if match:

            if current_section:
                sections.append(current_section)

            current_section = {
                "section_number": int(match.group(1)),
                "heading": match.group(2).strip(),
                "paragraphs": []
            }

        elif current_section:

            if current_section["paragraphs"]:
                current_section["paragraphs"][-1] += " " + line
            else:
                current_section["paragraphs"].append(line)

        else:
            preamble_lines.append(line)

    if current_section:
        sections.append(current_section)

    # Preserve introductory content as a separate chunk.
    preamble = " ".join(preamble_lines).strip()

    if preamble:
        all_chunks.append({
            "page": page_number,
            "section_number": None,
            "section_heading": "Introduction",
            "text": preamble
        })

    # Create section-aware chunks.
    for section in sections:

        section_chunks = split_section_into_chunks(
            section,
            page_number
        )

        all_chunks.extend(section_chunks)


# -----------------------------------------
# ASSIGN EXPERIMENTAL IDS
# -----------------------------------------

for index, chunk in enumerate(all_chunks, start=1):

    chunk["id"] = f"exp_chunk_{index}"


# -----------------------------------------
# SAVE EXPERIMENTAL CHUNKS
# -----------------------------------------

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

    json.dump(
        all_chunks,
        file,
        indent=4,
        ensure_ascii=False
    )


# -----------------------------------------
# DISPLAY RESULTS
# -----------------------------------------

print("\nSECTION-AWARE CHUNKING EXPERIMENT")
print("=" * 65)

print("Total chunks:", len(all_chunks))
print("Maximum chunk size:", CHUNK_SIZE)
print("Overlap: 0 characters")
print("Output:", OUTPUT_FILE)

for chunk in all_chunks:

    print("\n" + "-" * 65)

    print("ID:", chunk["id"])
    print("Page:", chunk["page"])
    print("Section:", chunk["section_heading"])
    print("Length:", len(chunk["text"]))
    print("Content:", chunk["text"])
