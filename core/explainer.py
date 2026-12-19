"""Generative-AI explanations with Claude (Anthropic)."""
from __future__ import annotations

import base64
import io
import json
import re

import anthropic
from PIL import Image

DEFAULT_MODEL = "claude-sonnet-5-5"

SYSTEM_PROMPT = """You are "Plant Doctor", a warm, practical plant-care expert who explains things to home
gardeners in plain, friendly language (no jargon without a quick explanation).

You receive a photo of a plant/leaf and, when available, the top predictions of a CNN classifier that was
trained ONLY on 14 crops (apple, blueberry, cherry, corn, grape, orange, peach, bell pepper, potato,
raspberry, soybean, squash, strawberry, tomato) and 38 healthy/disease classes.

Rules:
- Look at the photo yourself. If the CNN's prediction fits what you see, build on it. If the plant is clearly
  not one of those 14 crops (e.g. a monstera or pothos), or the CNN confidence is low, or what you see
  contradicts it, say so politely and give your own visual assessment instead.
- Be honest about uncertainty. Never invent certainty from a blurry or partial photo.
- Care advice must be specific and actionable (e.g. "water when the top 2-3 cm of soil is dry, roughly every
  7-10 days indoors" rather than "water regularly").
- Prefer the least-toxic treatments first (pruning, airflow, watering changes, neem/soap), then mention
  chemical options with a reminder to follow the label.
- If the image is not a plant, set is_plant=false and keep other fields short.
Always respond by calling the plant_report tool."""

REPORT_TOOL = {
    "name": "plant_report",
    "description": "Structured, friendly plant health report shown to the user.",
    "input_schema": {
        "type": "object",
        "properties": {
            "is_plant": {"type": "boolean"},
            "plant_name": {"type": "string", "description": "Common name"},
            "scientific_name": {"type": "string"},
            "identification_confidence": {"type": "string", "enum": ["high", "medium", "low"]},
            "agrees_with_cnn": {"type": "boolean", "description": "Does your assessment agree with the CNN's top prediction?"},
            "cnn_comment": {"type": "string", "description": "One friendly sentence on how the CNN result compares to what you see."},
            "about_the_plant": {"type": "string", "description": "2-4 friendly sentences: what it is, origin, fun fact, growth habit."},
            "watering": {
                "type": "object",
                "properties": {
                    "frequency": {"type": "string"},
                    "how_to_check": {"type": "string"},
                    "amount_and_method": {"type": "string"},
                    "overwatering_signs": {"type": "string"},
                    "underwatering_signs": {"type": "string"},
                },
                "required": ["frequency", "how_to_check", "amount_and_method"],
            },
            "light_and_environment": {"type": "string", "description": "Light, temperature, humidity, soil."},
            "health_status": {"type": "string", "enum": ["healthy", "mild", "moderate", "severe", "unknown"]},
            "diagnosis": {"type": "string", "description": "Name of the disease/problem, or 'Healthy'."},
            "condition_summary": {"type": "string", "description": "2-3 sentences describing what is visible on the leaf and what it means."},
            "why_is_it_struggling": {"type": "array", "items": {"type": "string"}, "description": "Likely causes, most likely first."},
            "treatment_steps": {"type": "array", "items": {"type": "string"}, "description": "Ordered, concrete steps to cure/manage it."},
            "organic_options": {"type": "array", "items": {"type": "string"}},
            "chemical_options": {"type": "array", "items": {"type": "string"}},
            "prevention_tips": {"type": "array", "items": {"type": "string"}},
            "recovery_outlook": {"type": "string", "description": "What to expect and how long recovery takes."},
            "urgency": {"type": "string", "enum": ["none", "low", "medium", "high"]},
        },
        "required": ["is_plant", "plant_name", "identification_confidence", "about_the_plant", "watering",
                     "health_status", "diagnosis", "condition_summary", "why_is_it_struggling",
                     "treatment_steps", "prevention_tips", "urgency"],
    },
}


LIST_FIELDS = ["why_is_it_struggling", "treatment_steps", "organic_options", "chemical_options", "prevention_tips"]
STATUSES = {"healthy", "mild", "moderate", "severe", "unknown"}
URGENCIES = {"none", "low", "medium", "high"}


def _maybe_json(v):
    if isinstance(v, str) and v.strip()[:1] in "{[":
        try:
            return json.loads(v)
        except json.JSONDecodeError:
            return v
    return v


def normalize_report(r: dict) -> dict:
    """Make the report safe to display whatever shape the model returned it in."""
    r = {k: _maybe_json(v) for k, v in (r or {}).items()}
    w = r.get("watering")
    if not isinstance(w, dict):
        r["watering"] = {"frequency": str(w) if w else "Not available", "how_to_check": "", "amount_and_method": ""}
    else:
        r["watering"] = {k: ("" if v is None else str(v)) for k, v in w.items()}
    for f in LIST_FIELDS:
        v = r.get(f)
        if v is None:
            r[f] = []
        elif isinstance(v, str):
            r[f] = [ln.strip(" -•*\t0123456789.)") for ln in v.splitlines() if ln.strip(" -•*\t")] or [v]
        elif not isinstance(v, list):
            r[f] = [str(v)]
        else:
            r[f] = [str(x) for x in v]
    for f in ("is_plant", "agrees_with_cnn"):
        if isinstance(r.get(f), str):
            r[f] = r[f].strip().lower() != "false"
    r.setdefault("is_plant", True)
    st = str(r.get("health_status", "unknown")).lower()
    r["health_status"] = st if st in STATUSES else "unknown"
    ug = str(r.get("urgency", "low")).lower()
    r["urgency"] = ug if ug in URGENCIES else "low"
    for f in ("plant_name", "scientific_name", "about_the_plant", "light_and_environment", "diagnosis",
              "condition_summary", "recovery_outlook", "cnn_comment", "identification_confidence"):
        if r.get(f) is not None and not isinstance(r[f], str):
            r[f] = str(r[f])
    return r


def image_to_b64(img: Image.Image, max_side: int = 1024) -> str:
    img = img.convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return base64.standard_b64encode(buf.getvalue()).decode()


def build_user_prompt(cnn_preds: list[dict] | None, context: dict) -> str:
    lines = []
    if cnn_preds:
        lines.append("CNN classifier top predictions:")
        for p in cnn_preds:
            lines.append(f"- {p['plant']} / {p['condition']}: {p['confidence']*100:.1f}%")
    else:
        lines.append("No CNN prediction available — identify the plant and its condition from the photo alone.")
    ctx = {k: v for k, v in context.items() if v}
    if ctx:
        lines.append("\nWhat the owner told us:")
        lines += [f"- {k}: {v}" for k, v in ctx.items()]
    lines.append("\nPlease analyse the photo and produce the plant_report.")
    return "\n".join(lines)


class PlantExplainer:
    def __init__(self, api_key: str, model: str = DEFAULT_MODEL):
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model

    def analyse(self, img: Image.Image, cnn_preds: list[dict] | None, context: dict) -> dict:
        msg = self.client.messages.create(
            model=self.model,
            max_tokens=2500,
            system=SYSTEM_PROMPT,
            tools=[REPORT_TOOL],
            tool_choice={"type": "auto"},  # newer models reject forced tool_choice
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": image_to_b64(img)}},
                    {"type": "text", "text": build_user_prompt(cnn_preds, context)},
                ],
            }],
        )
        for block in msg.content:
            if block.type == "tool_use" and isinstance(block.input, dict):
                return normalize_report(block.input)
        # Fallback: the model answered in text — pull out a JSON object if there is one.
        text = "".join(getattr(b, "text", "") for b in msg.content)
        match = re.search(r"\{.*\}", text, re.S)
        if match:
            try:
                return normalize_report(json.loads(match.group(0)))
            except json.JSONDecodeError:
                pass
        raise RuntimeError("Plant Doctor couldn't build a report this time — please press Analyse again.")

    def follow_up(self, report: dict, history: list[dict], question: str) -> str:
        system = (SYSTEM_PROMPT.split("Always respond")[0]
                  + "\nYou already produced this report for the user's plant:\n" + str(report)
                  + "\nAnswer follow-up questions briefly (under 150 words), warmly and specifically.")
        msgs = history + [{"role": "user", "content": question}]
        msg = self.client.messages.create(model=self.model, max_tokens=600, system=system, messages=msgs)
        return "".join(b.text for b in msg.content if b.type == "text")
