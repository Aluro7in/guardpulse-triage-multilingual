from pathlib import Path
from typing import Any, Dict, List, Optional

from jinja2 import Environment, FileSystemLoader, select_autoescape

TEMPLATES_DIR = Path(__file__).resolve().parent.parent / "templates"


def _get_env() -> Environment:
    return Environment(
        loader=FileSystemLoader(str(TEMPLATES_DIR)),
        autoescape=select_autoescape(["html", "xml"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )


def render_prompt(messages: List[Dict[str, str]], add_generation_prompt: bool = True) -> str:
    """Render instruction prompt using templates/chat_template.jinja."""
    env = _get_env()
    template = env.get_template("chat_template.jinja")
    return template.render(messages=messages, add_generation_prompt=add_generation_prompt)


def render_markdown_report(
    payload: Dict[str, Any],
    raw_input: Optional[str] = None,
    latency_seconds: Optional[float] = None,
) -> str:
    """Render a validated GuardPulse JSON payload as a Markdown dispatch brief."""
    env = _get_env()
    template = env.get_template("dispatch_report.md.jinja")
    return template.render(
        payload=payload,
        raw_input=raw_input,
        latency_seconds=latency_seconds,
    )


def render_html_card(payload: Dict[str, Any]) -> str:
    """Render a validated GuardPulse JSON payload as a standalone HTML incident card."""
    env = _get_env()
    template = env.get_template("incident_card.html.jinja")
    return template.render(payload=payload)
