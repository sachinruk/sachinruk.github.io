"""Reuse the reading times Quarto computes for listing cards on the posts too."""
import os
import re
from pathlib import Path

SITE = Path(os.getenv("QUARTO_PROJECT_OUTPUT_DIR", "_site"))
CARD = re.compile(
    r'<div class="quarto-post [^>]*data-listing-reading-time-sort="(\d+)"[^>]*>'
    r'.*?<h3 class="[^"]*listing-title[^"]*">\s*'
    r'<a href="(?:\./|/)?((?:blog|programming_tips)/[^"]+\.html)".*?</h3>',
    re.DOTALL,
)
LABEL = re.compile(r'<small class="reading-time">\d+ min read</small>')


def _label_card(match: re.Match) -> str:
    minutes, path = match.groups()
    label = f'<small class="reading-time">{minutes} min read</small>'
    post = SITE / path
    if post.exists():
        page = LABEL.sub("", post.read_text())
        title = page.find('<header id="title-block-header"')
        if title >= 0:
            end = page.index("</header>", title)
            post.write_text(page[:end] + label + page[end:])
    return match.group() + label


for name in ("index.html", "programming_tips.html"):
    listing = SITE / name
    if listing.exists():
        html = LABEL.sub("", listing.read_text())
        listing.write_text(CARD.sub(_label_card, html))
