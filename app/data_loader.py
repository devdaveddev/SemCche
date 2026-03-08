"""
Data loading and preprocessing for the 20 Newsgroups corpus.

Design decisions (justified below):
  1. We use sklearn's fetch_20newsgroups rather than downloading raw files from
     UCI — it provides the same data in a more convenient format with category
     labels already attached.
  2. We strip email-style headers (From, Subject, Organization, etc.) because
     they contain metadata (author names, domains) that leak category identity
     without contributing genuine semantic content.
  3. We remove quoted reply blocks (lines starting with ">", "In article …
     wrote:" preambles) because they duplicate content from other posts and
     would bias embeddings toward already-seen text.
  4. We strip email addresses, URLs, and file paths — these are noise for
     semantic similarity.
  5. We drop posts shorter than 50 characters after cleaning — there's
     insufficient signal to produce a meaningful 384-dim embedding.
"""

import re
from dataclasses import dataclass
from typing import List, Tuple

from sklearn.datasets import fetch_20newsgroups


@dataclass
class Document:
    """A cleaned document with its metadata."""
    doc_id: int
    text: str
    category: str
    original_index: int  # index in the raw dataset


# ---------------------------------------------------------------------------
# Cleaning helpers
# ---------------------------------------------------------------------------

# Matches common Usenet headers that appear at the top of posts.
_HEADER_RE = re.compile(
    r"^(From|Subject|Organization|Lines|Distribution|NNTP-Posting-Host|"
    r"Reply-To|Sender|X-Newsreader|Nntp-Posting-Host|Article-I\.D\.|"
    r"Keywords|Summary|Expires|Supersedes|References|Message-ID|Date|"
    r"In-Reply-To|Originator|News-Software):\s*.*$",
    re.MULTILINE | re.IGNORECASE,
)

# "In article <…> … wrote:" or "… writes:" preambles before quoted text.
_QUOTE_PREAMBLE_RE = re.compile(
    r"^.*(?:writes?|wrote|said)\s*:\s*$", re.MULTILINE | re.IGNORECASE
)

# Lines that are part of a quoted reply.
_QUOTED_LINE_RE = re.compile(r"^\s*>+.*$", re.MULTILINE)

# Email addresses.
_EMAIL_RE = re.compile(r"\S+@\S+\.\S+")

# URLs (http/ftp/gopher — the protocols people used in the '90s).
_URL_RE = re.compile(r"https?://\S+|ftp://\S+|gopher://\S+", re.IGNORECASE)

# Unix-style file paths.
_PATH_RE = re.compile(r"(?:/[\w.\-]+){2,}")

# Collapse multiple blank lines.
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")

# Signature separator (-- on its own line or with trailing whitespace).
_SIG_SEP_RE = re.compile(r"^-- ?\s*$", re.MULTILINE)


def clean_text(raw: str) -> str:
    """Apply all cleaning steps and return the processed body text."""
    text = raw

    # 1. Remove headers
    text = _HEADER_RE.sub("", text)

    # 2. Remove quoted reply preambles and quoted lines
    text = _QUOTE_PREAMBLE_RE.sub("", text)
    text = _QUOTED_LINE_RE.sub("", text)

    # 3. Remove everything after the signature separator (if present)
    sig_match = _SIG_SEP_RE.search(text)
    if sig_match:
        text = text[: sig_match.start()]

    # 4. Remove emails, URLs, file paths
    text = _EMAIL_RE.sub("", text)
    text = _URL_RE.sub("", text)
    text = _PATH_RE.sub("", text)

    # 5. Collapse whitespace
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    text = text.strip()

    return text


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_and_clean_dataset() -> Tuple[List[Document], List[str]]:
    """
    Download (or load from cache) the 20 Newsgroups dataset, clean every
    document, and return the surviving documents plus the list of category
    names.

    Returns
    -------
    documents : list[Document]
        Cleaned documents that passed the minimum-length filter.
    categories : list[str]
        The 20 newsgroup category names.
    """
    print("📥  Fetching 20 Newsgroups dataset …")
    dataset = fetch_20newsgroups(
        subset="all",
        remove=(),           # we do our own header/footer/quote removal
        shuffle=False,
    )

    categories = list(dataset.target_names)
    documents: List[Document] = []
    skipped = 0

    for idx, (raw_text, label_id) in enumerate(zip(dataset.data, dataset.target)):
        cleaned = clean_text(raw_text)

        # Drop posts that are too short after cleaning — insufficient signal
        # for a 384-dim embedding to capture anything meaningful.
        if len(cleaned) < 50:
            skipped += 1
            continue

        documents.append(Document(
            doc_id=len(documents),
            text=cleaned,
            category=categories[label_id],
            original_index=idx,
        ))

    print(f"✅  Loaded {len(documents)} documents ({skipped} dropped as too short)")
    return documents, categories
