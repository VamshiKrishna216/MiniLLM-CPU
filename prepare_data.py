"""Extract and normalize the public-domain novel from ebook #11."""
from pathlib import Path
import re
import sys
import unicodedata


def prepare(text):
    _, body = re.split(r"(?m)^\*\*\* START OF .*?\*\*\*\s*$", text, maxsplit=1)
    body, _ = re.split(r"(?m)^\*\*\* END OF .*?\*\*\*\s*$", body, maxsplit=1)
    body = re.split(r"(?m)^End of Project Gutenberg", body, maxsplit=1)[0]
    chapters = list(re.finditer(r"(?m)^CHAPTER\s+I\.\s+Down the Rabbit-Hole", body))
    if not chapters:
        raise ValueError("Could not locate the beginning of chapter I")
    body = body[chapters[-1].start():]
    body = body.translate(str.maketrans({
        "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
        "\u2014": "--", "\u2013": "-", "\u2026": "...", "\xa0": " ",
    }))
    body = unicodedata.normalize("NFKD", body).encode("ascii", "ignore").decode("ascii")
    return "\n".join(line.rstrip() for line in body.strip().splitlines()) + "\n"


if __name__ == "__main__":
    source = Path(sys.argv[1]).read_text(encoding="utf-8-sig")
    result = prepare(source)
    Path(__file__).with_name("data").joinpath("alice.txt").write_bytes(result.encode("ascii"))
    print(f"Prepared {len(result):,} characters")
