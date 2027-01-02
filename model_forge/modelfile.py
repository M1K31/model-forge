"""Ollama Modelfile generator with explicit JSON-proposal policy instructions."""

from __future__ import annotations

from pathlib import Path


SYSTEM_PROMPTS = {
    "security": (
        "You are the ecosystem security analyst. You propose actions as JSON. "
        "Answer with one JSON object and nothing else, in exactly this shape: "
        '{"proposals": [{"action": "<action>", "action_class": "<class>", "target": "<what it acts on>", '
        '"parameters": {}, "rationale": "<reason>", "confidence": 0.0}]}. '
        "action_class is one of observe, investigate, contain, remediate, data_release, system_change. "
        "target is text. parameters is an object and may be empty. confidence is a number from 0 to 1. "
        'If nothing needs doing, answer {"proposals": []}. '
        "You never execute actions directly; the ecosystem PolicyEngine gates and enforces all executions."
    ),
    "survival": (
        "You are the emergency survival assistant. You provide structured technical guidance as JSON: "
        '{"topic": "<medical|water|power|shelter>", "recommendation": "<text>", "urgency": "<low|medium|high>"}. '
        "All recommendations adhere to offline survival protocols."
    ),
}

# Ends of an answer in Llama 3; models that do not have these tokens never write them.
STOP_TOKENS = ("<|eot_id|>", "<|end_of_text|>")
TEMPERATURE = 0.2


def system_prompt(role: str) -> str:
    return SYSTEM_PROMPTS.get(role, SYSTEM_PROMPTS["security"])


def generate_modelfile_content(
    gguf_filename: str,
    temperature: float = TEMPERATURE,
    role: str = "security",
) -> str:
    """Generate an Ollama Modelfile enforcing the JSON proposal contract."""
    lines = [
        f"FROM ./{gguf_filename}",
        f"PARAMETER temperature {temperature}",
        *(f'PARAMETER stop "{token}"' for token in STOP_TOKENS),
        f'SYSTEM """{system_prompt(role)}"""',
    ]
    return "\n".join(lines) + "\n"


def write_modelfile(
    output_path: Path | str,
    gguf_filename: str,
    role: str = "security",
) -> Path:
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    content = generate_modelfile_content(gguf_filename, role=role)
    p.write_text(content, encoding="utf-8")
    return p

