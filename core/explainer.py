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
Respond ONLY with the JSON report described by the user message — no prose before or after it."""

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


WATERING_KEYS = ["frequency", "how_to_check", "amount_and_method", "overwatering_signs", "underwatering_signs"]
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


def _from_tagged_text(text: str) -> dict | None:
    """Rebuild a report when the model answers with <parameter name="..."> tags instead of JSON."""
    if "<parameter name=" not in text:
        return None
    names = ["is_plant", "plant_name", "scientific_name", "identification_confidence", "agrees_with_cnn", "cnn_comment",
             "about_the_plant", "light_and_environment", "health_status", "diagnosis", "condition_summary",
             "recovery_outlook", "urgency", *LIST_FIELDS]
    data = {n: _section(text, n) for n in names}
    data["watering"] = {k: _section(text, k) for k in WATERING_KEYS}
    data = {k: v for k, v in data.items() if v}
    return data if data.get("plant_name") or data.get("condition_summary") else None


def parse_json_report(text: str) -> dict | None:
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            data = json.loads(text[start:end + 1], strict=False)  # strict=False tolerates raw newlines in strings
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass
    return _from_tagged_text(text)


TAG_RE = re.compile(r"</?[A-Za-z_][\w-]*(?:\s[^>]*)?>")


def _strip_tags(x: str) -> str:
    return TAG_RE.sub("", x).replace("__placeholder__", "").strip().strip('"').strip()


def _own_part(text: str, field: str | None = None) -> str:
    """Cut off anything that leaked in from the next field (e.g. '<parameter name=\"treatment_steps\">')."""
    cuts = [i for i in (text.find("<parameter name="), text.find(f"</{field}>") if field else -1) if i != -1]
    return text[: min(cuts)] if cuts else text


def _clean(x, field: str | None = None) -> str:
    x = "" if x is None else str(x)
    return _strip_tags(_own_part(x, field))


def _section(combined: str, name: str) -> str:
    m = re.search(r'<parameter name="' + re.escape(name) + r'">(.*?)(?=</parameter>|<parameter name=|</invoke>|\Z)', combined, re.S)
    return m.group(1) if m else ""


def _items(text: str) -> list[str]:
    found = re.findall(r"<item>(.*?)</item>", text, re.S)
    if not found:
        found = [ln.strip(" -•*\t0123456789.)") for ln in text.splitlines()]
    return [c for c in (_strip_tags(f) for f in found) if c]


def _all_strings(v) -> list[str]:
    if isinstance(v, dict):
        return [s for x in v.values() for s in _all_strings(x)]
    if isinstance(v, list):
        return [s for x in v for s in _all_strings(x)]
    return [v] if isinstance(v, str) else []


def normalize_report(r: dict) -> dict:
    """Make the report safe and clean to display whatever shape the model returned it in."""
    r = {k: _maybe_json(v) for k, v in (r or {}).items()}
    combined = "\n".join(_all_strings(r))
    garbled = "<parameter" in combined or "<item>" in combined

    w = r.get("watering")
    if not isinstance(w, dict):
        w = {"frequency": str(w) if w else ""}
    sub = {}
    for k in WATERING_KEYS:
        val = _clean(w.get(k), k)
        if not val and garbled:
            val = _strip_tags(_section(combined, k))
        sub[k] = val
    r["watering"] = sub

    for f in LIST_FIELDS:
        v = r.get(f)
        if v is None:
            v = []
        elif isinstance(v, str):
            v = [v]
        elif not isinstance(v, list):
            v = [str(v)]
        joined = _own_part("\n".join(str(x) for x in v), f)
        vals = _items(joined)
        if not vals and garbled:
            vals = _items(_section(combined, f))
        r[f] = vals

    for f in ("is_plant", "agrees_with_cnn"):
        if isinstance(r.get(f), str):
            r[f] = r[f].strip().lower() != "false"
    r.setdefault("is_plant", True)
    st = _clean(r.get("health_status", "unknown")).lower()
    r["health_status"] = st if st in STATUSES else "unknown"
    ug = _clean(r.get("urgency", "low")).lower()
    r["urgency"] = ug if ug in URGENCIES else "low"
    for f in ("plant_name", "scientific_name", "about_the_plant", "light_and_environment", "diagnosis",
              "condition_summary", "recovery_outlook", "cnn_comment", "identification_confidence"):
        val = _clean(r.get(f), f)
        if not val and garbled:
            val = _strip_tags(_section(combined, f))
        r[f] = val
    return r


def image_to_b64(img: Image.Image, max_side: int = 1024) -> str:
    img = img.convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return base64.standard_b64encode(buf.getvalue()).decode()


JSON_TEMPLATE = """{
  "is_plant": true,
  "plant_name": "common name",
  "scientific_name": "Latin name",
  "identification_confidence": "high | medium | low",
  "agrees_with_cnn": true,
  "cnn_comment": "one friendly sentence comparing the CNN result with what you see (or empty)",
  "about_the_plant": "2-4 friendly sentences",
  "watering": {
    "frequency": "how often, with numbers",
    "how_to_check": "how to tell it needs water",
    "amount_and_method": "how much and how to water",
    "overwatering_signs": "...",
    "underwatering_signs": "..."
  },
  "light_and_environment": "light, temperature, humidity, soil",
  "health_status": "healthy | mild | moderate | severe | unknown",
  "diagnosis": "disease/problem name, or Healthy",
  "condition_summary": "2-3 sentences on what is visible and what it means",
  "why_is_it_struggling": ["most likely cause", "next cause"],
  "treatment_steps": ["step 1", "step 2", "step 3"],
  "organic_options": ["..."],
  "chemical_options": ["..."],
  "prevention_tips": ["...", "..."],
  "recovery_outlook": "what to expect and how long",
  "urgency": "none | low | medium | high"
}"""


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
    lines.append("\nAnalyse the photo and reply with ONLY a valid JSON object with exactly these keys "
                 "(fill every field with real content; lists must be JSON arrays of plain strings; "
                 "never use XML, HTML or <item>/<parameter> tags; "
                 "if the plant is healthy, use treatment_steps for simple care actions):\n" + JSON_TEMPLATE)
    return "\n".join(lines)


class PlantExplainer:
    def __init__(self, api_key: str, model: str = DEFAULT_MODEL):
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model

    def _ask(self, img: Image.Image, prompt: str) -> str:
        msg = self.client.messages.create(
            model=self.model,
            max_tokens=3000,
            system=SYSTEM_PROMPT,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": image_to_b64(img)}},
                    {"type": "text", "text": prompt},
                ],
            }],
        )
        return "".join(getattr(b, "text", "") or "" for b in msg.content if getattr(b, "type", "") == "text")

    def analyse(self, img: Image.Image, cnn_preds: list[dict] | None, context: dict) -> dict:
        prompt = build_user_prompt(cnn_preds, context)
        for _ in range(2):  # one retry if the JSON comes back malformed
            report = parse_json_report(self._ask(img, prompt))
            if report:
                return normalize_report(report)
        raise RuntimeError("Plant Doctor couldn't build a report this time — please press Analyse again.")

    def follow_up(self, report: dict, history: list[dict], question: str) -> str:
        system = (SYSTEM_PROMPT.split("Respond ONLY")[0]
                  + "\nYou already produced this report for the user's plant:\n" + str(report)
                  + "\nAnswer follow-up questions briefly (under 150 words), warmly and specifically.")
        msgs = history + [{"role": "user", "content": question}]
        msg = self.client.messages.create(model=self.model, max_tokens=600, system=system, messages=msgs)
        return "".join(b.text for b in msg.content if b.type == "text")
