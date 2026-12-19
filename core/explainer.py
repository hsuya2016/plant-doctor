"""Generative-AI explanations with Claude (Anthropic).

Claude is asked for a simple labelled plain-text report (KEY: value lines and "- " bullet lists).
Plain text is far more reliable than JSON/tool calls for this model. Every answer then goes through
`normalize_report`, which strips any stray markup tags (<item>, <parameter name="...">, <frequency>, ...)
while KEEPING the text inside them, and moves text that leaked into the wrong section back where it belongs.
"""
from __future__ import annotations

import base64
import html as _html
import io
import json
import re

import anthropic
from PIL import Image

DEFAULT_MODEL = "claude-sonnet-5-5"
BUILD = "build 6 · tag-safe"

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
- If the image is not a plant, write IS_PLANT: no and keep other fields short.
Write plain text only: never use XML, HTML, JSON, markdown headings or any <tags>."""

# label in the model's answer -> field name in the report
SCALAR_LABELS = {
    "IS_PLANT": "is_plant", "PLANT_NAME": "plant_name", "SCIENTIFIC_NAME": "scientific_name",
    "IDENTIFICATION_CONFIDENCE": "identification_confidence", "AGREES_WITH_CNN": "agrees_with_cnn",
    "CNN_COMMENT": "cnn_comment", "ABOUT_THE_PLANT": "about_the_plant",
    "WATERING_FREQUENCY": "frequency", "WATERING_HOW_TO_CHECK": "how_to_check",
    "WATERING_AMOUNT_AND_METHOD": "amount_and_method", "OVERWATERING_SIGNS": "overwatering_signs",
    "UNDERWATERING_SIGNS": "underwatering_signs", "LIGHT_AND_ENVIRONMENT": "light_and_environment",
    "HEALTH_STATUS": "health_status", "DIAGNOSIS": "diagnosis", "CONDITION_SUMMARY": "condition_summary",
    "RECOVERY_OUTLOOK": "recovery_outlook", "URGENCY": "urgency",
}
LIST_LABELS = {
    "WHY_IS_IT_STRUGGLING": "why_is_it_struggling", "TREATMENT_STEPS": "treatment_steps",
    "ORGANIC_OPTIONS": "organic_options", "CHEMICAL_OPTIONS": "chemical_options",
    "PREVENTION_TIPS": "prevention_tips",
}
WATERING_KEYS = ["frequency", "how_to_check", "amount_and_method", "overwatering_signs", "underwatering_signs"]
LIST_FIELDS = list(LIST_LABELS.values())
TEXT_FIELDS = ["plant_name", "scientific_name", "identification_confidence", "cnn_comment", "about_the_plant",
               "light_and_environment", "health_status", "diagnosis", "condition_summary", "recovery_outlook", "urgency"]
ALL_FIELDS = set(TEXT_FIELDS) | set(LIST_FIELDS) | set(WATERING_KEYS) | {"is_plant", "agrees_with_cnn", "watering"}
STATUSES = {"healthy", "mild", "moderate", "severe", "unknown"}
URGENCIES = {"none", "low", "medium", "high"}

REPORT_FORMAT = """PLANT_NAME: common name
SCIENTIFIC_NAME: Latin name
IS_PLANT: yes or no
IDENTIFICATION_CONFIDENCE: high, medium or low
AGREES_WITH_CNN: yes or no (write "n/a" if there was no CNN prediction)
CNN_COMMENT: one friendly sentence comparing the CNN result with what you see (or "n/a")
ABOUT_THE_PLANT: 2-4 friendly sentences
WATERING_FREQUENCY: how often, with numbers
WATERING_HOW_TO_CHECK: how to tell it needs water
WATERING_AMOUNT_AND_METHOD: how much and how to water
OVERWATERING_SIGNS: what too much water looks like
UNDERWATERING_SIGNS: what too little water looks like
LIGHT_AND_ENVIRONMENT: light, temperature, humidity, soil
HEALTH_STATUS: healthy, mild, moderate, severe or unknown
DIAGNOSIS: disease/problem name, or Healthy
CONDITION_SUMMARY: 2-3 sentences on what is visible and what it means
WHY_IS_IT_STRUGGLING:
- most likely cause
- next cause
TREATMENT_STEPS:
- step one
- step two
- step three
ORGANIC_OPTIONS:
- option
CHEMICAL_OPTIONS:
- option (or "- None needed")
PREVENTION_TIPS:
- tip
- tip
RECOVERY_OUTLOOK: what to expect and how long
URGENCY: none, low, medium or high"""

# ---------------------------------------------------------------- cleaning helpers
# Any markup tag: <item>, </item>, <parameter name="0">, </why_is_it_struggling>, <frequency>, <invoke ...> ...
# Requires a letter or "/" right after "<", so "<2 cm" or "a < b" are left alone.
TAG_RE = re.compile(r"</?[A-Za-z_][\w:.-]*(?:\s[^<>]*)?/?>")
FIELD_MARKER_RE = re.compile(r"""<parameter\s+name\s*=\s*["']([^"']*)["']\s*>?""")
BULLET_RE = re.compile(r"^\s*(?:[-•*·]+|\d+[.)])\s+")


# Leftovers the main pattern can miss: tags that never close ('<parameter name="0"' at the end of a line),
# and the same words written as HTML entities ('&lt;item&gt;').
LOOSE_TAG_RE = re.compile(r"<\s*/?\s*(?:parameter|item|invoke|function_calls|frequency|antml)\b[^<>\n]*>?", re.I)


def _untag(t: str, repl: str) -> str:
    if "&lt;" in t or "&gt;" in t or "&quot;" in t:
        t = _html.unescape(t)
    t = TAG_RE.sub(repl, t)
    t = LOOSE_TAG_RE.sub(repl, t)
    return t.replace("__placeholder__", " ")


def strip_tags(text) -> str:
    """Remove every markup tag but keep the words; tidy whitespace."""
    if text is None:
        return ""
    t = _untag(str(text), " ")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\s*\n\s*", "\n", t).strip()
    return t.strip('"').strip()


def to_items(text) -> list[str]:
    """Split text into bullet items. Tags such as <item> or <parameter name="0"> act as separators."""
    if text is None:
        return []
    t = _untag(str(text), "\n")
    items = []
    for line in t.splitlines():
        line = BULLET_RE.sub("", line).strip().strip('"').strip()
        line = line.replace("__placeholder__", "").strip()
        if line and line not in {"-", "n/a", "N/A"}:
            items.append(line)
    return items


def _redistribute(r: dict) -> dict:
    """Text after <parameter name="treatment_steps"> (a real field name) belongs to that field, not this one."""
    moved: dict[str, list[str]] = {}

    def split_value(v: str) -> str:
        parts = FIELD_MARKER_RE.split(v)  # [before, name1, after1, name2, after2, ...]
        keep = [parts[0]]
        for name, chunk in zip(parts[1::2], parts[2::2]):
            if name in ALL_FIELDS:
                moved.setdefault(name, []).append(re.split(r"</parameter\s*>", chunk)[0])
            else:  # "0", "1", "__placeholder__" ... just a separator
                keep.append("\n" + chunk)
        return "".join(keep)

    def walk(v):
        if isinstance(v, str):
            return split_value(v)
        if isinstance(v, list):
            # A list whose entries contain a real field marker must be handled as ONE text, because the
            # entries after the marker belong to the other field.
            flat = [x for x in v if isinstance(x, str)]
            if len(flat) == len(v) and any(m in ALL_FIELDS for x in flat for m in FIELD_MARKER_RE.findall(x)):
                return split_value("\n".join(flat))
            return [walk(x) for x in v]
        if isinstance(v, dict):
            return {k: walk(x) for k, x in v.items()}
        return v

    r = {k: walk(v) for k, v in r.items()}
    for name, chunks in moved.items():
        if name in WATERING_KEYS:
            w = r.setdefault("watering", {}) if isinstance(r.get("watering"), dict) else {}
            r["watering"] = w
            if not strip_tags(w.get(name)):
                w[name] = "\n".join(chunks)
        elif name in LIST_FIELDS:
            existing = r.get(name)
            existing_items = to_items("\n".join(existing) if isinstance(existing, list) else existing)
            if not existing_items:
                r[name] = chunks
            else:
                r[name] = (existing if isinstance(existing, list) else [existing]) + chunks
        elif not strip_tags(r.get(name)):
            r[name] = "\n".join(chunks)
    return r


def _maybe_json(v):
    """'["a", "b"]' -> ['a', 'b'];  '{"frequency": ...}' -> dict;  lists are checked item by item."""
    if isinstance(v, list):
        out = []
        for x in v:
            y = _maybe_json(x)
            out.extend(y if isinstance(y, list) else [y])
        return out
    if isinstance(v, str):
        t = _untag(v, " ").strip()
        if t[:1] in "{[" and t[-1:] in "}]":
            try:
                return json.loads(t, strict=False)
            except json.JSONDecodeError:
                return v
    return v


def _deep_strip(v):
    if isinstance(v, str):
        return strip_tags(v)
    if isinstance(v, list):
        return [_deep_strip(x) for x in v]
    if isinstance(v, dict):
        return {k: _deep_strip(x) for k, x in v.items()}
    return v


def _yes(v, default=True) -> bool:
    if isinstance(v, bool):
        return v
    s = strip_tags(v).lower()
    if not s or s.startswith("n/a"):
        return default
    return not s.startswith(("no", "false"))


def normalize_report(r: dict) -> dict:
    """Return a clean report: every field present, right type, no markup anywhere."""
    r = dict(r or {})
    for k, v in list(r.items()):  # JSON-in-a-string
        r[k] = _maybe_json(v)
    r = _redistribute(r)
    for k, v in list(r.items()):  # data blocks that were wrapped inside tags
        r[k] = _maybe_json(v)

    out: dict = {}
    w = r.get("watering")
    if not isinstance(w, dict):
        w = {"frequency": w} if w else {}
    for k in WATERING_KEYS:
        w.setdefault(k, r.get(k))
    out["watering"] = {k: " ".join(strip_tags(w.get(k)).split("\n")) for k in WATERING_KEYS}

    for f in LIST_FIELDS:
        v = r.get(f)
        if isinstance(v, list):
            items = [i for x in v for i in to_items(x)]
        else:
            items = to_items(v)
        out[f] = [i for i in items if i.lower() not in {"none", "n/a"}] or ([] if f != "chemical_options" else [])
        if f == "chemical_options" and not out[f] and any(i.lower() == "none" for i in items):
            out[f] = ["None needed"]

    for f in TEXT_FIELDS:
        out[f] = " ".join(strip_tags(r.get(f)).split("\n"))
    if out["cnn_comment"].lower().startswith("n/a"):
        out["cnn_comment"] = ""

    out["is_plant"] = _yes(r.get("is_plant"), True)
    out["agrees_with_cnn"] = _yes(r.get("agrees_with_cnn"), True)
    st = out["health_status"].lower().split()[0] if out["health_status"] else "unknown"
    out["health_status"] = st if st in STATUSES else "unknown"
    ug = out["urgency"].lower().split()[0] if out["urgency"] else "low"
    out["urgency"] = ug if ug in URGENCIES else "low"
    if out["identification_confidence"]:
        ic = out["identification_confidence"].lower().split()[0]
        out["identification_confidence"] = ic if ic in {"high", "medium", "low"} else out["identification_confidence"]
    return _deep_strip(out)  # final safety net: nothing tag-like can survive


# ---------------------------------------------------------------- parsing the model's answer
LABEL_LINE_RE = re.compile(r"^\s*[*#\s]*([A-Za-z][A-Za-z_ ]{2,}?)\s*\**\s*:\s*\**\s*(.*)$")


def parse_labelled(text: str) -> dict | None:
    """Parse 'KEY: value' lines and '- bullet' lists."""
    data: dict = {}
    current = None
    buf: list[str] = []

    def flush():
        if current is None:
            return
        field, is_list = current
        joined = "\n".join(buf).strip()
        if field in WATERING_KEYS:
            data.setdefault("watering", {})[field] = joined
        else:
            data[field] = joined
    for raw in (text or "").splitlines():
        m = LABEL_LINE_RE.match(TAG_RE.sub("", raw))
        key = m.group(1).strip().upper().replace(" ", "_") if m else None
        if key in SCALAR_LABELS or key in LIST_LABELS:
            flush()
            current = (SCALAR_LABELS[key], False) if key in SCALAR_LABELS else (LIST_LABELS[key], True)
            buf = [m.group(2)] if m.group(2).strip() else []
        elif current is not None:
            buf.append(raw)
    flush()
    return data if (data.get("plant_name") or data.get("condition_summary") or data.get("diagnosis")) else None


def _looks_like_report(d) -> bool:
    return isinstance(d, dict) and any(d.get(k) for k in ("plant_name", "condition_summary", "diagnosis"))


def parse_json_report(text: str) -> dict | None:
    t = re.sub(r"^```(?:json)?|```$", "", (text or "").strip(), flags=re.M).strip()
    start, end = t.find("{"), t.rfind("}")
    if start != -1 and end > start:
        try:
            data = json.loads(t[start:end + 1], strict=False)
        except json.JSONDecodeError:
            return None
        return data if _looks_like_report(data) else None  # ignore small inner blocks like {"frequency": ...}
    return None


def _from_tagged_text(text: str) -> dict | None:
    """Rebuild a report when the answer is made of <parameter name="field">...</parameter> blocks."""
    if "<parameter" not in (text or ""):
        return None
    data = _redistribute({"_": "<parameter name=\"_\">" + text})
    data.pop("_", None)
    return data if _looks_like_report(data) else None


def parse_report(text: str) -> dict | None:
    """Try every format the model might use; the first one that yields a report wins."""
    for parser in (parse_labelled, parse_json_report, _from_tagged_text):
        data = parser(text)
        if data:
            return normalize_report(data)
    return None


# ---------------------------------------------------------------- API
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
    lines.append(
        "\nAnalyse the photo and reply in EXACTLY this plain-text format: every label in capitals followed by a colon, "
        "list items on their own lines starting with \"- \". Fill every field with real content. If the plant is healthy, "
        "use TREATMENT_STEPS for simple care actions. Plain text only, no tags, no JSON, no markdown.\n\n" + REPORT_FORMAT)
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
        for _ in range(2):  # one retry if the answer can't be read
            report = parse_report(self._ask(img, prompt))
            if report:
                return report
        raise RuntimeError("Plant Doctor couldn't build a report this time — please press Analyse again.")

    def follow_up(self, report: dict, history: list[dict], question: str) -> str:
        system = (SYSTEM_PROMPT.split("Write plain text only")[0]
                  + "\nYou already produced this report for the user's plant:\n" + json.dumps(report, ensure_ascii=False)
                  + "\nAnswer follow-up questions briefly (under 150 words), warmly and specifically. "
                    "Plain text only, no tags.")
        msgs = history + [{"role": "user", "content": question}]
        msg = self.client.messages.create(model=self.model, max_tokens=600, system=system, messages=msgs)
        text = "".join(getattr(b, "text", "") or "" for b in msg.content if getattr(b, "type", "") == "text")
        return strip_tags(text) or "Sorry, I couldn't answer that — please try asking again."
