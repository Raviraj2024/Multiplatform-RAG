from dataclasses import dataclass
from urllib.parse import urljoin

from bs4 import BeautifulSoup, Tag


@dataclass(slots=True)
class HtmlSection:
    label: str
    level: int
    section_path: list[str]
    text: str


CONTENT_TAGS = {
    "p",
    "li",
    "blockquote",
    "pre",
    "td",
    "th",
    "figcaption",
    "summary",
    "dt",
    "dd",
}
FALLBACK_TEXT_CONTAINERS = {"div", "section", "article"}
HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
NOISY_SELECTORS = [
    "script",
    "style",
    "noscript",
    "svg",
    "template",
    "iframe",
    "canvas",
    "nav",
    "footer",
    "form",
    "button",
    "select",
    "textarea",
    "[aria-hidden='true']",
    "[hidden]",
    ".cookie",
    ".cookies",
    ".cookie-banner",
    ".modal",
    ".newsletter",
    ".subscribe",
    ".advertisement",
    ".ads",
    ".ad",
]


def extract_labeled_sections(html: str, base_url: str | None = None) -> list[HtmlSection]:
    soup = BeautifulSoup(html, "html.parser")
    for noisy in soup.select(", ".join(NOISY_SELECTORS)):
        noisy.decompose()

    title = _clean_text(soup.title.get_text(" ")) if soup.title else "Document"
    body = _main_content_root(soup)
    sections: list[HtmlSection] = []
    heading_stack: list[tuple[int, str]] = []
    current_label = title
    current_level = 0
    current_parts: list[str] = []

    for element in body.descendants:
        if not isinstance(element, Tag):
            continue
        if element.name in HEADING_TAGS:
            _flush_section(
                sections=sections,
                label=current_label,
                level=current_level,
                section_path=[label for _, label in heading_stack] or [title],
                parts=current_parts,
            )
            current_parts = []
            current_level = int(element.name[1])
            current_label = _clean_text(element.get_text(" ")) or title
            heading_stack = [
                (level, label) for level, label in heading_stack if level < current_level
            ]
            heading_stack.append((current_level, current_label))
        elif element.name in CONTENT_TAGS and not _has_content_parent(element):
            text = _extract_block_text(element, base_url)
            if text:
                current_parts.append(text)
        elif (
            element.name in FALLBACK_TEXT_CONTAINERS
            and not _has_content_parent(element)
            and not _has_structural_children(element)
        ):
            text = _clean_text(element.get_text(" "))
            if text:
                current_parts.append(text)

    _flush_section(
        sections=sections,
        label=current_label,
        level=current_level,
        section_path=[label for _, label in heading_stack] or [title],
        parts=current_parts,
    )
    if sections:
        return sections

    fallback = _clean_text(body.get_text(" "))
    return [
        HtmlSection(label=title, level=0, section_path=[title], text=fallback)
    ] if fallback else []


def _flush_section(
    sections: list[HtmlSection],
    label: str,
    level: int,
    section_path: list[str],
    parts: list[str],
) -> None:
    unique_parts = list(dict.fromkeys(part for part in parts if _is_useful_text(part)))
    text = "\n".join(unique_parts)
    if text:
        sections.append(
            HtmlSection(
                label=label,
                level=level,
                section_path=section_path,
                text=text,
            )
        )


def _clean_text(text: str) -> str:
    return " ".join(text.split())


def _main_content_root(soup: BeautifulSoup) -> Tag:
    for selector in ("main", "article", "[role='main']", "#content", ".content"):
        match = soup.select_one(selector)
        if match:
            return match
    return soup.body or soup


def _has_content_parent(element: Tag) -> bool:
    parent = element.parent
    while isinstance(parent, Tag):
        if parent.name in CONTENT_TAGS:
            return True
        if parent.name in {"body", "main", "article", "section"}:
            return False
        parent = parent.parent
    return False


def _has_structural_children(element: Tag) -> bool:
    return any(
        isinstance(child, Tag)
        and child.name in (CONTENT_TAGS | HEADING_TAGS | FALLBACK_TEXT_CONTAINERS)
        for child in element.children
    )


def _extract_block_text(element: Tag, base_url: str | None) -> str:
    if element.name == "pre":
        return element.get_text("\n", strip=True)

    parts: list[str] = []
    for child in element.children:
        if isinstance(child, Tag) and child.name == "a":
            text = _clean_text(child.get_text(" "))
            href = child.get("href")
            if text and href and base_url:
                parts.append(f"{text} ({urljoin(base_url, href)})")
            elif text:
                parts.append(text)
        else:
            text = _clean_text(child.get_text(" ") if isinstance(child, Tag) else str(child))
            if text:
                parts.append(text)
    return _clean_text(" ".join(parts))


def _is_useful_text(text: str) -> bool:
    if len(text) < 24:
        return False
    lowered = text.lower()
    boilerplate = {
        "accept cookies",
        "cookie settings",
        "privacy policy",
        "terms of use",
        "sign up",
        "subscribe",
        "share this",
    }
    return not any(term in lowered for term in boilerplate)
