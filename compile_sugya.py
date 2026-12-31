#!/usr/bin/env python3
"""
Thinking with the Talmud — Mode 1 Sugya Compiler (compile_sugya.py)

Fetches canonical Hebrew/Aramaic, English, and Rashi for any Talmudic page (daf)
from the Sefaria API, runs a multi-stage structured inquiry pipeline modeled on
Elie Schulman's Kiddushin 31b method, verifies Hebrew quotes against Sefaria,
and writes a SugyaLabSpec JSON file into data/ (updating data/index.json).

Zero third-party dependencies required (uses Python 3 standard library only).

Usage:
  export GEMINI_API_KEY="..."      # or ANTHROPIC_API_KEY or OPENAI_API_KEY
  python3 compile_sugya.py "Bava Metzia 2a"
  python3 compile_sugya.py "Berakhot 2a" --provider claude --sugya 1
  python3 compile_sugya.py "Kiddushin 31b" --dry-run
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import sys
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
SCHEMA_PATH = BASE_DIR / "schema" / "sugya_lab_schema.json"
EXEMPLAR_PATH = DATA_DIR / "kiddushin-31b.json"
INDEX_PATH = DATA_DIR / "index.json"

DEFAULT_MODELS = {
    "gemini": "gemini-2.5-pro",
    "claude": "claude-sonnet-4-20250514",
    "openai": "gpt-4.1",
}

THINKING_MOVES_RUBRIC = """
THE ELIE SCHULMAN TALMUDIC THINKING RUBRIC:
Core Voice & Discipline:
- Direct, clear, concrete over abstract. No filler, no sermonizing, no exclamation points, no emojis.
- Primary Hebrew/Aramaic text is authoritative. Never paraphrase a Hebrew/Aramaic concept into English without explicitly flagging what nuance is lost.
- Never ask trivia questions ("Who said X?"). Ask questions that expose assumptions, framing, limits, hidden categories, or scope boundaries.
- Interactive prompts must NEVER give away the insight before the user tries the exercise.
- Maintain textual discipline: state clearly what this passage does NOT resolve on its own.

Select ONLY the 4 to 8 moves that genuinely exist in this specific sugya (do not force moves that aren't in the text):
1. Question the Question (Beyond Translation) -> widgetType: "choice"
   Why did the Gemara/Mishnah have to ask this at all? Where does dictionary translation stop short of observable practice?
2. Operationalize in Thoughts, Words, Actions (Positive & Negative Test) -> widgetType: "sorter"
   What concrete conduct counts as fulfilling the principle, and what subtle cases fail it?
3. Spot Framing & Asymmetry (e.g., Prohibitions vs. Affirmative Actions, Case A vs. Case B) -> widgetType: "pattern"
   How does the text frame its examples, and what unstated possibility does that asymmetry raise?
4. Probe Practical Limits (The Action/Concept Spectrum) -> widgetType: "spectrum"
   Take one concise legal term and stretch it from minimum arrangement to maximum personal obligation.
5. Examine Structure, Order, and Pairings -> widgetType: "pairs"
   Notice deliberate pairings or sequence while staying honest about what the text states vs. leaves unsaid.
6. Test Scope Across Cases (Stress-Test a Follow-Up Question or Rule) -> widgetType: "fit"
   Apply a subsequent Gemara question or principle against EVERY earlier case, not just the easiest one.
7. Split Hidden Categories (Separate Blended Concepts) -> widgetType: "splitter"
   Disaggregate two distinct issues ordinary speech lumps together (e.g., property cost vs. opportunity cost of time, ownership vs. possession, intent vs. outcome).
8. Human Reality & Textual Boundaries -> widgetType: "arc"
   Zoom out to the lived human reality behind the law, paired with a True/False discipline check on what this passage cannot resolve alone.
""".strip()


# ---------------------------------------------------------------------------
# HTTP & Sefaria Ingestion
# ---------------------------------------------------------------------------

def http_json(
    url: str,
    method: str = "GET",
    headers: Optional[Dict[str, str]] = None,
    payload: Optional[Dict[str, Any]] = None,
    timeout: int = 120,
) -> Dict[str, Any]:
    req_headers = {"User-Agent": "TalmudThinkingLabCompiler/1.0"}
    if headers:
        req_headers.update(headers)
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}:\n{body[:1200]}") from exc


def strip_html(text: str) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"<[^>]+>", "", cleaned)
    cleaned = cleaned.replace("&nbsp;", " ").replace("&quot;", '"').replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    return re.sub(r"[ \t]+", " ", cleaned).strip()


def flatten_text_list(node: Any) -> List[str]:
    if isinstance(node, str):
        return [strip_html(node)]
    if isinstance(node, list):
        out: List[str] = []
        for item in node:
            out.extend(flatten_text_list(item))
        return out
    return []


def fetch_sefaria_daf(ref: str) -> Dict[str, Any]:
    """Fetch canonical Hebrew/Aramaic, English, and linked Rashi from Sefaria API."""
    sefaria_ref = ref.strip().replace(" ", ".")
    encoded = urllib.parse.quote(sefaria_ref)

    text_url = f"https://www.sefaria.org/api/v3/texts/{encoded}?version=hebrew&version=english"
    text_data = http_json(text_url)

    he_segments: List[str] = []
    en_segments: List[str] = []
    for v in text_data.get("versions", []):
        lang = v.get("language") or v.get("actualLanguage")
        if lang == "he" and not he_segments:
            he_segments = flatten_text_list(v.get("text", []))
        elif lang == "en" and not en_segments:
            en_segments = flatten_text_list(v.get("text", []))

    if not he_segments:
        # Fallback to v1/texts endpoint if v3 structure differs
        fallback = http_json(f"https://www.sefaria.org/api/texts/{encoded}?context=0&pad=0")
        he_segments = flatten_text_list(fallback.get("he", []))
        en_segments = flatten_text_list(fallback.get("text", []))

    # Fetch linked Rashi comments
    links_url = f"https://www.sefaria.org/api/links/{encoded}?with_text=1"
    rashi_comments: List[Dict[str, str]] = []
    try:
        links = http_json(links_url)
        if isinstance(links, list):
            for lk in links:
                coll = (lk.get("collectiveTitle", {}) or {}).get("en", "")
                if coll == "Rashi" or str(lk.get("ref", "")).startswith("Rashi on "):
                    r_he = strip_html(" ".join(flatten_text_list(lk.get("he", ""))))
                    r_en = strip_html(" ".join(flatten_text_list(lk.get("text", ""))))
                    if r_he:
                        rashi_comments.append({
                            "anchorRef": lk.get("anchorRef", ""),
                            "ref": lk.get("ref", ""),
                            "he": r_he,
                            "en": r_en,
                        })
    except Exception as exc:
        print(f"[warn] Could not fetch Rashi links from Sefaria: {exc}", file=sys.stderr)

    canonical_ref = text_data.get("ref") or ref
    segments = []
    max_len = max(len(he_segments), len(en_segments))
    for i in range(max_len):
        segments.append({
            "index": i + 1,
            "he": he_segments[i] if i < len(he_segments) else "",
            "en": en_segments[i] if i < len(en_segments) else "",
        })

    return {
        "ref": canonical_ref,
        "sefariaUrl": f"https://www.sefaria.org/{urllib.parse.quote(canonical_ref.replace(' ', '.'))}",
        "segments": segments,
        "rashi": rashi_comments,
    }


# ---------------------------------------------------------------------------
# Multi-Provider LLM Adapter (Gemini, Claude, OpenAI)
# ---------------------------------------------------------------------------

def detect_provider(requested: str) -> Tuple[str, str]:
    env_map = {
        "gemini": "GEMINI_API_KEY",
        "claude": "ANTHROPIC_API_KEY",
        "openai": "OPENAI_API_KEY",
    }
    if requested != "auto":
        key = os.environ.get(env_map[requested], "").strip()
        if not key:
            raise RuntimeError(f"Provider '{requested}' selected, but {env_map[requested]} is not set in environment.")
        return requested, key

    for prov in ("gemini", "claude", "openai"):
        key = os.environ.get(env_map[prov], "").strip()
        if key:
            return prov, key
    raise RuntimeError(
        "No AI provider API key found. Set one of GEMINI_API_KEY, ANTHROPIC_API_KEY, or OPENAI_API_KEY."
    )


def extract_json_object(raw_text: str) -> Dict[str, Any]:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"Model did not return a JSON object. Raw response:\n{raw_text[:800]}")
    return json.loads(text[start : end + 1])


def call_llm_json(
    provider: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
) -> Dict[str, Any]:
    if provider == "gemini":
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{urllib.parse.quote(model)}:generateContent?key={urllib.parse.quote(api_key)}"
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.25,
                "responseMimeType": "application/json",
            },
        }
        resp = http_json(url, method="POST", payload=payload)
        parts = resp["candidates"][0]["content"]["parts"]
        raw = "".join(p.get("text", "") for p in parts)
        return extract_json_object(raw)

    if provider == "claude":
        url = "https://api.anthropic.com/v1/messages"
        payload = {
            "model": model,
            "max_tokens": 8192,
            "temperature": 0.25,
            "system": system_prompt + "\nReturn ONLY valid JSON with no markdown prose outside the JSON object.",
            "messages": [{"role": "user", "content": user_prompt}],
        }
        headers = {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        }
        resp = http_json(url, method="POST", headers=headers, payload=payload)
        raw = "".join(b.get("text", "") for b in resp.get("content", []) if b.get("type") == "text")
        return extract_json_object(raw)

    if provider == "openai":
        url = "https://api.openai.com/v1/chat/completions"
        payload = {
            "model": model,
            "temperature": 0.25,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {"Authorization": f"Bearer {api_key}"}
        resp = http_json(url, method="POST", headers=headers, payload=payload)
        raw = resp["choices"][0]["message"]["content"]
        return extract_json_object(raw)

    raise ValueError(f"Unsupported provider: {provider}")


# ---------------------------------------------------------------------------
# Hebrew Grounding & Schema Verification Gate
# ---------------------------------------------------------------------------

def normalize_hebrew(text: str, strip_matres: bool = False) -> str:
    """Strip nikkud, cantillation marks, punctuation, and extra whitespace for substring verification."""
    decomposed = unicodedata.normalize("NFD", text)
    # Remove Hebrew combining marks (U+0591 to U+05C7)
    no_marks = "".join(ch for ch in decomposed if not ("\u0591" <= ch <= "\u05c7"))
    # Keep Hebrew letters and spaces only
    letters_only = re.sub(r"[^\u05d0-\u05ea\s]", " ", no_marks)
    norm = re.sub(r"\s+", " ", letters_only).strip()
    if strip_matres:
        # Tolerate ktiv maleh vs ktiv chaser differences (e.g., כיבוד vs כבוד)
        norm = re.sub(r"(?<=[\u05d0-\u05ea])[יו]+(?=[\u05d0-\u05ea])", "", norm)
    return norm


def verify_hebrew_grounding(spec: Dict[str, Any], daf_data: Dict[str, Any]) -> Tuple[int, List[str]]:
    """Verify every Hebrew quote in sourceText and phrases against the canonical Sefaria text + Rashi."""
    corpus_raw = " ".join([s["he"] for s in daf_data["segments"]] + [r["he"] for r in daf_data["rashi"]])
    corpus_norm = normalize_hebrew(corpus_raw, strip_matres=False)
    corpus_ktiv = normalize_hebrew(corpus_raw, strip_matres=True)

    def is_grounded(q: str) -> bool:
        n1 = normalize_hebrew(q, strip_matres=False)
        if n1 in corpus_norm:
            return True
        n2 = normalize_hebrew(q, strip_matres=True)
        return len(n2) >= 4 and n2 in corpus_ktiv

    checked = 0
    warnings: List[str] = []

    for seg in spec.get("sourceText", {}).get("segments", []):
        q = seg.get("he", "")
        if len(normalize_hebrew(q)) >= 6:
            checked += 1
            if not is_grounded(q):
                warnings.append(f"sourceText segment '{seg.get('phraseKey')}' not found verbatim in Sefaria text: {q[:60]}")

    for rseg in spec.get("sourceText", {}).get("rashiSegments", []):
        q = rseg.get("he", "")
        if len(normalize_hebrew(q)) >= 6:
            checked += 1
            if not is_grounded(q):
                warnings.append(f"rashiSegment '{rseg.get('phraseKey')}' not found verbatim in Sefaria Rashi: {q[:60]}")

    for move in spec.get("moves", []):
        q = move.get("hebrew", "")
        chunks = [c.strip() for c in re.split(r"\.\.\.|·", q) if len(normalize_hebrew(c)) >= 6]
        for chunk in chunks:
            checked += 1
            if not is_grounded(chunk):
                warnings.append(f"Move {move.get('id')} quote not found verbatim in Sefaria daf/Rashi: {chunk[:60]}")

    return checked, warnings


def validate_spec_structure(spec: Dict[str, Any]) -> List[str]:
    errors: List[str] = []
    for req in ("id", "ref", "title", "subtitle", "sourceText", "phrases", "moves"):
        if req not in spec or not spec[req]:
            errors.append(f"Missing required top-level field: {req}")

    if "id" in spec and not re.match(r"^[a-z0-9-]+$", str(spec["id"])):
        errors.append(f"Field 'id' must be lowercase kebab-case: {spec['id']}")

    valid_widgets = {"choice", "sorter", "pattern", "spectrum", "pairs", "fit", "splitter", "arc"}
    moves = spec.get("moves", [])
    if not isinstance(moves, list) or len(moves) < 3:
        errors.append("Expected at least 3 moves in 'moves'.")
    for i, m in enumerate(moves, 1):
        for field in ("id", "shortTitle", "title", "kicker", "hebrew", "translit", "english", "nuance", "intro", "widgetType", "widgetPrompt", "insight", "reflectPrompt", "toolkitQuestion"):
            if field not in m:
                errors.append(f"Move #{i} missing field '{field}'")
        wt = m.get("widgetType")
        if wt not in valid_widgets:
            errors.append(f"Move #{i} has invalid widgetType '{wt}'")
        for lens_field in ("intro", "widgetPrompt"):
            obj = m.get(lens_field, {})
            if not all(k in obj for k in ("explorer", "student", "deep")):
                errors.append(f"Move #{i} '{lens_field}' must contain explorer, student, and deep keys.")

    # Optional jsonschema check if installed
    try:
        import jsonschema  # type: ignore
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        jsonschema.validate(instance=spec, schema=schema)
    except ImportError:
        pass
    except Exception as exc:
        errors.append(f"JSON Schema validation error: {exc}")

    return errors


# ---------------------------------------------------------------------------
# Multi-Stage Pipeline
# ---------------------------------------------------------------------------

def slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug or "sugya"


def format_daf_for_prompt(daf_data: Dict[str, Any], max_rashi: int = 25) -> str:
    lines = [f"CANONICAL REFERENCE: {daf_data['ref']}", "", "=== PRIMARY TEXT SEGMENTS (SEFARIA) ==="]
    for s in daf_data["segments"]:
        lines.append(f"[Seg {s['index']}] HE: {s['he']}")
        if s["en"]:
            lines.append(f"[Seg {s['index']}] EN: {s['en']}")
    lines.append("")
    lines.append("=== RASHI ON THIS DAF (SEFARIA) ===")
    for r in daf_data["rashi"][:max_rashi]:
        lines.append(f"[{r['anchorRef']}] Rashi HE: {r['he']}")
    return "\n".join(lines)


def stage_segment_daf(provider: str, api_key: str, model: str, daf_data: Dict[str, Any]) -> List[Dict[str, Any]]:
    sys_prompt = "You are a Talmudic text segmenter. Identify discrete sugyot (coherent units of discussion) on a Talmud page. Return JSON only."
    user_prompt = f"""
Analyze the Sefaria segments for {daf_data['ref']} and list the 1 to 5 distinct sugyot on this page.
Return JSON with this exact shape:
{{
  "sugyot": [
    {{
      "index": 1,
      "title": "Short descriptive title",
      "startSegment": 1,
      "endSegment": 4,
      "summary": "One-sentence summary of the core question or debate"
    }}
  ]
}}

{format_daf_for_prompt(daf_data, max_rashi=10)}
""".strip()
    out = call_llm_json(provider, api_key, model, sys_prompt, user_prompt)
    return out.get("sugyot", [])


def stage_detect_moves(
    provider: str,
    api_key: str,
    model: str,
    daf_data: Dict[str, Any],
    chosen_sugya: Dict[str, Any],
    focus_hint: Optional[str],
) -> Dict[str, Any]:
    start_i = int(chosen_sugya.get("startSegment", 1))
    end_i = int(chosen_sugya.get("endSegment", len(daf_data["segments"])))
    focused_segments = [s for s in daf_data["segments"] if start_i <= s["index"] <= end_i]
    subset = dict(daf_data, segments=focused_segments)

    sys_prompt = (
        "You are an expert Talmudic pedagogue applying Elie Schulman's analytical inquiry method. "
        "Treat primary Hebrew/Aramaic as authoritative. Return JSON only."
    )
    user_prompt = f"""
{THINKING_MOVES_RUBRIC}

TARGET SUGYA: {chosen_sugya.get('title', daf_data['ref'])} (Segments {start_i}-{end_i})
{f"USER FOCUS: {focus_hint}" if focus_hint else ""}

TASK (Stage 2 — Move Detection & Translation Nuance Audit):
1. Select the 5 to 8 thinking moves from the rubric that genuinely arise from THIS exact Hebrew/Aramaic text and Rashi.
2. For each move, quote the EXACT Hebrew/Aramaic substring from the Sefaria text below (do not alter or invent words).
3. Run a Translation Nuance Audit: flag every Hebrew/Aramaic word or idiom where English translation loses legal, grammatical, or conceptual nuance.
4. Identify what this sugya does NOT resolve on its own (textual discipline).

Return JSON:
{{
  "sugyaTitle": "...",
  "selectedMoves": [
    {{
      "moveNumber": 1,
      "shortTitle": "...",
      "widgetType": "choice|sorter|pattern|spectrum|pairs|fit|splitter|arc",
      "exactHebrewQuote": "...",
      "rashiQuote": "...",
      "translationNuance": "...",
      "coreInquiry": "...",
      "interactiveIdea": "..."
    }}
  ],
  "scopeBoundary": "What related question belongs to other sources and cannot be resolved solely from this passage."
}}

{format_daf_for_prompt(subset, max_rashi=20)}
""".strip()
    return call_llm_json(provider, api_key, model, sys_prompt, user_prompt)


def stage_compile_spec(
    provider: str,
    api_key: str,
    model: str,
    daf_data: Dict[str, Any],
    chosen_sugya: Dict[str, Any],
    move_plan: Dict[str, Any],
    slug: str,
) -> Dict[str, Any]:
    exemplar = EXEMPLAR_PATH.read_text(encoding="utf-8")
    schema_text = SCHEMA_PATH.read_text(encoding="utf-8")

    start_i = int(chosen_sugya.get("startSegment", 1))
    end_i = int(chosen_sugya.get("endSegment", len(daf_data["segments"])))
    focused_segments = [s for s in daf_data["segments"] if start_i <= s["index"] <= end_i]
    subset = dict(daf_data, segments=focused_segments)

    sys_prompt = (
        "You compile Talmudic inquiry plans into valid SugyaLabSpec JSON. "
        "CRITICAL: Every Hebrew/Aramaic string in sourceText.segments, rashiSegments, phrases, and moves.hebrew "
        "MUST be copied verbatim from the provided Sefaria text/Rashi. Never invent Hebrew. "
        "Match the direct, concrete, non-preachy voice of the Gold Standard exemplar. Return JSON only."
    )
    user_prompt = f"""
Compile the move plan below into a complete, valid SugyaLabSpec JSON object.

REQUIRED METADATA:
- "id": "{slug}"
- "ref": "{daf_data['ref']}"
- "sefariaUrl": "{daf_data['sefariaUrl']}"
- "compiledAt": "{datetime.date.today().isoformat()}"

SCHEMA:
{schema_text}

GOLD STANDARD EXEMPLAR (match this structure, widget field names, tone, and 3-lens depth):
{exemplar}

MOVE PLAN FROM STAGE 2:
{json.dumps(move_plan, ensure_ascii=False, indent=2)}

CANONICAL SEFARIA SOURCE TEXT & RASHI (quote Hebrew verbatim from here ONLY):
{format_daf_for_prompt(subset, max_rashi=20)}
""".strip()
    return call_llm_json(provider, api_key, model, sys_prompt, user_prompt)


def update_index(spec: Dict[str, Any], rel_file: str) -> None:
    if INDEX_PATH.exists():
        idx = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    else:
        idx = {"sugyot": []}

    entry = {
        "id": spec["id"],
        "ref": spec["ref"],
        "title": spec["title"],
        "file": rel_file,
    }
    existing = [s for s in idx.get("sugyot", []) if s.get("id") != spec["id"]]
    existing.append(entry)
    idx["sugyot"] = existing
    INDEX_PATH.write_text(json.dumps(idx, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compile any Talmud daf from Sefaria into an interactive SugyaLabSpec JSON."
    )
    parser.add_argument("ref", help='Talmud reference, e.g. "Bava Metzia 2a" or "Berakhot 2a"')
    parser.add_argument("--provider", choices=["auto", "gemini", "claude", "openai"], default="auto")
    parser.add_argument("--model", default=None, help="Override default model for the chosen provider")
    parser.add_argument("--sugya", type=int, default=1, help="1-based sugya index on the daf (default: 1)")
    parser.add_argument("--focus", default=None, help="Optional topic or phrase to focus on")
    parser.add_argument("--slug", default=None, help="Custom output slug (default: derived from ref)")
    parser.add_argument("--dry-run", action="store_true", help="Fetch Sefaria text only without calling an LLM")
    parser.add_argument("--list-sugyot", action="store_true", help="Run Stage 1 segmentation only and print sugyot")
    args = parser.parse_args()

    print(f"[1/4] Fetching canonical text and Rashi from Sefaria for: {args.ref}")
    daf_data = fetch_sefaria_daf(args.ref)
    print(f"      Retrieved {len(daf_data['segments'])} text segments and {len(daf_data['rashi'])} Rashi comments.")

    if args.dry_run:
        for s in daf_data["segments"][:8]:
            print(f"  Seg {s['index']}: {s['he'][:90]}")
        print("[dry-run] Complete. No LLM calls made.")
        return 0

    provider, api_key = detect_provider(args.provider)
    model = args.model or DEFAULT_MODELS[provider]
    print(f"      Using provider={provider}, model={model}")

    print("[2/4] Segmenting daf into discrete sugyot...")
    sugyot = stage_segment_daf(provider, api_key, model, daf_data)
    if not sugyot:
        sugyot = [{"index": 1, "title": daf_data["ref"], "startSegment": 1, "endSegment": len(daf_data["segments"]), "summary": ""}]

    for sg in sugyot:
        print(f"      ({sg.get('index')}) {sg.get('title')} [Segs {sg.get('startSegment')}-{sg.get('endSegment')}] — {sg.get('summary')}")

    if args.list_sugyot:
        return 0

    chosen = next((s for s in sugyot if int(s.get("index", 0)) == args.sugya), sugyot[0])
    print(f"[3/4] Detecting thinking moves & auditing translation nuances for: {chosen.get('title')}")
    move_plan = stage_detect_moves(provider, api_key, model, daf_data, chosen, args.focus)

    base_slug = args.slug or (slugify(daf_data["ref"]) + (f"-s{args.sugya}" if args.sugya > 1 else ""))
    print(f"[4/4] Compiling SugyaLabSpec JSON -> data/{base_slug}.json")
    spec = stage_compile_spec(provider, api_key, model, daf_data, chosen, move_plan, base_slug)

    # Verification Gate
    struct_errors = validate_spec_structure(spec)
    checked_quotes, hebrew_warnings = verify_hebrew_grounding(spec, daf_data)

    print(f"\n--- Verification Report ---")
    print(f"Structure errors: {len(struct_errors)}")
    for err in struct_errors:
        print(f"  [ERROR] {err}")
    print(f"Hebrew quotes checked against Sefaria: {checked_quotes} | Warnings: {len(hebrew_warnings)}")
    for w in hebrew_warnings:
        print(f"  [WARN]  {w}")

    out_path = DATA_DIR / f"{base_slug}.json"
    out_path.write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    update_index(spec, f"data/{base_slug}.json")
    print(f"\nSaved: {out_path}")
    print(f"Updated catalog: {INDEX_PATH}")
    print("Preview locally with: python3 -m http.server 8000  ->  http://localhost:8000")
    return 1 if struct_errors else 0


if __name__ == "__main__":
    sys.exit(main())
