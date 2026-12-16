"""Report helpers. References are built from real sources, never from the LLM."""
import re


def format_references(sources: list[dict]) -> str:
    if not sources:
        return "## References\n\n_No sources were collected._"
    lines = ["## References", ""]
    for s in sources:
        title = s.get("title") or s["url"]
        if s.get("type") == "document":
            lines.append(f"- **[S{s['id']}]** {title} (uploaded document)")
        else:
            lines.append(f"- **[S{s['id']}]** [{title}]({s['url']})")
    return "\n".join(lines)


def strip_invalid_citations(text: str, valid_ids: set[int]) -> str:
    """Remove [S#] tags that point to sources that do not exist (LLM hallucinations)."""
    return re.sub(
        r"\[S(\d+)\]", lambda m: m.group(0) if int(m.group(1)) in valid_ids else "", text
    )


def assemble_report(query: str, body: str, sources: list[dict]) -> str:
    return f"# Research Report: {query}\n\n{body.strip()}\n\n{format_references(sources)}\n"
