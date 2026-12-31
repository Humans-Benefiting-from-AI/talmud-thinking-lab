# Thinking with the Talmud — Mode 1 Engine

A local compiler and static web renderer that turns any page (*daf*) of the Talmud into an interactive inquiry lab modeled on the Kiddushin 31b method.

## Directory Layout

- `index.html` — Generic, mobile-friendly interactive renderer (loads any compiled JSON from `data/`).
- `compile_sugya.py` — Zero-dependency Python 3 compiler (Sefaria API ingestion, 3-stage inquiry pipeline, Hebrew grounding verification).
- `schema/sugya_lab_schema.json` — Formal JSON Schema for `SugyaLabSpec`.
- `data/kiddushin-31b.json` — Gold-standard sugya spec (also used as the few-shot exemplar by the compiler).
- `data/index.json` — Catalog of compiled sugyot shown in the app's Sugya Switcher.

## Quickstart on Mac

### 1. Set any one AI provider key (from 1Password — never commit keys)
```bash
export GEMINI_API_KEY="your-key"
# or:
export ANTHROPIC_API_KEY="your-key"
# or:
export OPENAI_API_KEY="your-key"
```

### 2. Preview a daf from Sefaria (no AI tokens used)
```bash
python3 compile_sugya.py "Bava Metzia 2a" --dry-run
```

### 3. List the discrete sugyot on a daf
```bash
python3 compile_sugya.py "Bava Metzia 2a" --list-sugyot
```

### 4. Compile a sugya into an interactive lab
```bash
python3 compile_sugya.py "Bava Metzia 2a"
# Specify provider, model, or sugya number:
python3 compile_sugya.py "Berakhot 2a" --provider claude --sugya 1
```
The compiler writes `data/<slug>.json`, verifies every Hebrew quote against Sefaria's canonical text and Rashi, and registers it in `data/index.json`.

### 5. Run the interactive app locally
```bash
python3 -m http.server 8000
```
Open `http://localhost:8000` in your browser. Use the **Sugya Switcher** in the header to move between compiled sugyot.

To deploy to GitHub Pages or `elieschulman.com`, publish this folder as static files (keep `compile_sugya.py` local or in a private repo).
