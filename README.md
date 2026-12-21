# ⚒️ DataSmith

> **Realistic synthetic data for dev, testing, and demos.**  
> No training. No GPU. No cloud calls. Pick a domain, edit the schema, generate.

[![CI](https://github.com/AshayK003/DataSmith/actions/workflows/ci.yml/badge.svg)](https://github.com/AshayK003/DataSmith/actions/workflows/ci.yml)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](https://www.gnu.org/licenses/agpl-3.0)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/downloads/)
[![uv](https://img.shields.io/badge/uv-package%20manager-black)](https://docs.astral.sh/uv/)

---

## Why DataSmith?

Most synthetic data tools require ML training (SDV, CTGAN), cloud calls (GPT), or GPU hours. DataSmith takes a different approach: **it generates data from statistical metadata alone**.

A Schema Knowledge Graph stores real dataset schemas (column names, types, distributions) crawled from Kaggle, UCI, and direct URLs. An Imperfection Fingerprint engine captures null patterns, outlier profiles, and noise signatures from real data. The generator composes these into realistic datasets using numpy/scipy — no training, no API calls.

DataSmith also includes a **batched iterative generation mode** that measures quality per batch (KS statistics, null-rate drift, correlation preservation) and adjusts parameters between batches — producing statistically closer distributions without adding ML or LLM dependencies.

**When to use it:**
- You need test data that *looks real* (not random noise) for QA or staging environments
- You're building a demo and need plausible data across domains
- You want correlated imperfections (nulls, outliers, skewed distributions) in your test data
- You need reproducible datasets (seed-based, deterministic)

**When not to use it:** If you need multi-column correlations or deep statistical fidelity to a specific source dataset — DataSmith generates columns independently. Add SDV ([optional dep](#development)) for correlation support.

---

## Quick Start

```bash
git clone https://github.com/AshayK003/DataSmith.git
cd DataSmith
uv sync
uv run streamlit run app.py
```

Open **http://localhost:8501** → select a domain → edit schema → generate → download.

---

## Architecture

```
┌──────────────────────────────────────────────┐
│              Streamlit UI (app.py)            │
│  pages/01_Generate.py → AG Grid → export     │
└────────────┬─────────────────────────────────┘
             │ calls
┌────────────▼─────────────────────────────────┐
│     Batched Pipeline (pipeline.py)           │
│  generate → evaluate → adjust → next batch  │
└────────────┬─────────────────────────────────┘
             │ calls
┌────────────▼─────────────────────────────────┐
│          Generation Engine (engine.py)        │
│  schema_from_kg() → generate_dataset()       │
│      │           │              │             │
│  ┌───▼───┐  ┌────▼─────┐  ┌────▼──────┐     │
│  │Schema │  │ Schema   │  │ Generator │     │
│  │  KG   │  │Enricher  │  │ (numpy/   │     │
│  │(SQLite)│  │(semantic │  │  scipy)   │     │
│  │       │  │ types)   │  │           │     │
│  └───────┘  └──────────┘  └────┬──────┘     │
│                                 │             │
│                           ┌────▼──────┐      │
│                           │ Injector  │      │
│                           │(nulls,    │      │
│                           │ outliers, │      │
│                           │ noise)    │      │
│                           └────┬──────┘      │
│                                 │             │
│                           ┌────▼──────┐      │
│                           │ Critique  │      │
│                           │(LLM audit │      │
│                           │ vs prompt,│      │
│                           │ drop/fix) │      │
│                           └────┬──────┘      │
│                                │              │
│                           ┌────▼──────┐      │
│                           │ Validator │      │
│                           │(integer,  │      │
│                           │ bounds,   │      │
│                           │ format,   │      │
│                           │ diversity)│      │
│                           └────┬──────┘      │
│                                │              │
│                           ┌────▼──────┐      │
│                           │  Return   │      │
│                           │ DataFrame │      │
│                           └───────────┘      │
│                          (↻ auto-retry       │
│                           on validation      │
│                           failure up to      │
│                           3 × seed+1)        │
└──────────────────────────────────────────────┘
         ▲
         │ crawls
┌────────┴──────────────────────────────────────┐
│           Schema Crawler (crawler.py)          │
│  KaggleHub │ UCI Archive │ Direct URLs        │
└───────────────────────────────────────────────┘
```

### Layer Responsibilities

| Layer | What It Does | Key Files |
|-------|-------------|-----------|
| **UI** | Streamlit frontend — domain selection, schema editor (AG Grid), preview, CSV/JSON export | `app.py`, `pages/01_Generate.py`, `pages/02_About.py` |
| **Pipeline** | Iterative batched generation with per-batch quality feedback, retry, and parameter adjustment | `generation/pipeline.py` |
| **Engine** | Orchestrates generation: schema resolution → enrichment → data generation → correlation → imperfection injection → validation → retry | `generation/engine.py` |
| **Schema Enricher** | Maps column names to semantic types (year→integer, email→email-generator), injects missing constraints (min/max, distribution hints), and sets semantic descriptions | `schema/enricher.py` |
| **Correlation Engine** | Induces pairwise column correlations via Iman-Conover rank-matching — reorders values to match target rho while preserving marginal distributions | `generation/correlator.py` |
| **Generator** | numpy/scipy-based column generation (numeric, integer, text, boolean, datetime). Text values drawn from 20+ word banks and regex-driven generators for names, locations, IDs, emails, categories, and more | `generation/generator.py`, `generation/text_profiles.py` |
| **Critique** | LLM-powered audit that reviews generated data against the original prompt, drops extra columns, fixes types, clamps unrealistic values | `llm/critique.py` |
| **Knowledge Graph** | SQLite-backed schema store with FTS5 search — domains, datasets, column schemas, LLM cache, imperfection profiles | `schema/knowledge_graph.py` |
| **Crawler** | Multi-source schema extraction from Kaggle, UCI Archive, and direct CSV URLs | `schema/crawler.py` |
| **Quality Validator** | Post-generation validation: integer-column fraction check, bounds enforcement, email format, null integrity, diversity gate — auto-retries on failure | `quality/validator.py` |
| **Imperfections** | Statistical analysis + injection of nulls (MCAR/MAR/MNAR), outliers (IQR), noise (rounding), distribution skew | `imperfections/*.py` |
| **LLM** | OpenAI-compatible client with provider abstraction (Groq, OpenRouter, Gemini) — optional NL → schema discovery | `llm/*.py` |

---

## Project Structure

```                               
📦 datasmith/
├── core/database.py          # SQLite with WAL mode + context manager
├── schema/
│   ├── models.py             # Pydantic models for datasets & columns
│   ├── knowledge_graph.py    # KG CRUD, FTS5 search, domain queries
│   ├── enricher.py           # Semantic column-name → type mapping + constraints
│   └── crawler.py            # Multi-source schema extraction
├── quality/
│   └── validator.py          # Post-generation quality checks + auto-retry
├── imperfections/
│   ├── analyzer.py           # Statistical analysis of real data
│   ├── profiles.py           # Domain imperfection fingerprints
│   └── injector.py           # Apply imperfections to clean data
├── generation/
│   ├── engine.py             # Pipeline orchestrator
│   ├── generator.py          # numpy/scipy data generation
│   ├── text_profiles.py      # Word banks + regex-based text generators (names, locations, IDs, categories)
│   ├── correlator.py         # Iman-Conover pairwise correlation induction
│   ├── pipeline.py           # Batched iterative generation with quality feedback
│   ├── quality.py            # KS-stat, null-rate, correlation metrics
│   └── adjuster.py           # Parameter adjustment between batches
├── llm/
│   ├── client.py             # OpenAI-compatible API client
│   ├── discovery.py          # NL → schema discovery pipeline
│   ├── critique.py           # LLM audit of generated data vs original prompt
│   └── schemas.py            # Pydantic response models
└── ui/
    ├── components.py         # Shared UI components (header, cards)
    └── icons.py              # Lucide SVG icon library

📦 pages/
├── 01_Generate.py            # Main generation UI
└── 02_About.py               # About / credits page

📦 scripts/
├── crawl_and_analyze.py      # Batch crawl + analyze all domains
├── crawl_schemas.py          # Legacy CLI (crawl only)
└── analyze_domains.py        # Domain fingerprint analysis CLI

📦 tests/                     # 160 tests across 11 files
```

---

## Environment Variables

| Variable | Required | Default | Purpose |
|----------|----------|---------|---------|
| `LLM_API_KEY` | No | — | Catch-all API key for NL → schema discovery |
| `LLM_BASE_URL` | No | Gemini endpoint | Base URL for OpenAI-compatible LLM API |
| `LLM_MODEL` | No | Gemini's `gemini-2.0-flash` | Model name |

No env vars needed for generation. Only required if using the **Natural Language → Schema** feature (it requires an LLM provider).

Alternatively, configure your LLM provider in the UI — open the **LLM Configuration** expander on the Generate page, select your provider from the preset dropdown (Gemini, Groq, OpenRouter, OpenCode Zen, or Custom), paste your API key, and go. The UI config overrides any env-var settings for the session.

---

## Development

### Setup

```bash
uv sync --dev          # Install all deps including dev
uv run pytest          # Run all tests
```

### Code Flow (Adding a New Domain)

1. **Add seed data** in `schema/crawler.py` → `SEED_DATASETS` dict with domain name and dataset URLs
2. **Run crawler** `uv run python scripts/crawl_and_analyze.py` to populate the KG
3. **Run analyzer** `uv run python scripts/analyze_domains.py --domain <name>` to extract imperfection fingerprints
4. **Test generation** — the new domain appears in the Streamlit UI dropdown automatically

### Code Flow (Adding a New Column Type)

1. Add a sampler function in `generation/generator.py` (e.g., `_sample_mytype`)
2. Add the type→sampler mapping in `generate_column()`'s dispatch logic
3. Add the type option in `pages/01_Generate.py`'s AG Grid type dropdown
4. Add tests in `tests/test_generation.py`

### Linting

```bash
uv run flake8 datasmith/ tests/ --max-line-length=100 --exclude=.venv
```

---

## Testing

```bash
uv run pytest                    # All tests
uv run pytest -v                 # Verbose output
uv run pytest tests/test_generation.py --tb=long  # Detailed traceback
uv run pytest -k "edge"          # Only edge-case tests
uv run pytest --cov=datasmith    # Coverage report
```

**160 tests** across 11 files. Test structure mirrors source structure:

| Test File | What It Covers | Tests |
|-----------|---------------|-------|
| `test_batched_pipeline.py` | Quality metrics, parameter adjustment, batched generation loop | 20 |
| `test_generation.py` | Core generator, pipeline, schema resolution | 24 |
| `test_generation_edge.py` | Edge cases: empty schema, degenerate distributions, reversed ranges | 4 |
| `test_imperfections.py` | Analyzer + injector: nulls, outliers, noise, skew, profiles | 30 |
| `test_injector_edge.py` | Injector edge cases: missing columns, self-referencing correlations, all-NaN | 6 |
| `test_knowledge_graph.py` | KG CRUD: domains, datasets, columns, cache, profiles, migration | 16 |
| `test_llm.py` | LLM discovery: caching, parsing, response → schema mapping | 10 |
| `test_llm_client.py` | LLM client: config, error handling, timeouts | 4 |
| `test_enricher.py` | Semantic schema enrichment: integer types, distributions, constraint injection | 14 |
| `test_correlator.py` | Correlation engine: induction, marginal preservation, NaN, multi-pair, integration | 9 |
| `test_validator.py` | Quality checks: integer/bounds/format/null/diversity gates, auto-retry integration | 22 |

### Writing Tests

- Use `np.random.default_rng(seed)` for reproducible random output
- Test with edge values: `0`, `NaN`, `None`, empty strings, reversed date ranges
- Follow existing patterns — pytest classes with descriptive test method names

---

## Deployment

### Streamlit Cloud (Free)

1. Push to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io), connect your repo
3. Set **Python version** to `3.11` in Advanced Settings
4. Set **Command**: `streamlit run app.py`
5. (Optional) Set secrets via Streamlit Cloud dashboard if using LLM discovery

The app writes the SQLite database to Streamlit Cloud's ephemeral storage. Data persists within a session. For persistent storage, set `DATASMITH_DB_PATH` to an external path.

### Render (Free Tier)

```bash
# Build command
uv sync --dev

# Start command
uv run streamlit run app.py --server.port $PORT --server.headless true
```

---

## Common Troubleshooting

### Overriding Year Ranges

Year-type columns default to `[current_year - 10, current_year]`. Override via the API:
```python
from datasmith.schema.enricher import enrich_schema
schema = enrich_schema(raw_columns, year_start=2010, year_end=2025)
```
Only affects year columns — pass `year_start`/`year_end` to control the range without editing the schema manually.

### Other Issues

| Problem | Likely Cause | Fix |
|---------|-------------|-----|
| `streamlit-aggrid` import error | Missing dependency | `uv sync` (reinstalls all deps) |
| LLM discovery returns nothing | Missing or invalid `LLM_API_KEY` | Set API key in environment, verify provider endpoint |
| No domains in dropdown | KG not seeded | `uv run python scripts/crawl_and_analyze.py` |
| "Generation failed" error | Invalid schema params (min > max, negative std) | Check column bounds in the schema editor |
| AG Grid shows no data after edit | Streamlit re-run reset state | Grid auto-persists in session_state — should be stable |
| Crawler fails on all URLs | Network issue or stale dataset URLs | Check `SEED_DATASETS` in `crawler.py`, replace dead URLs |
| Tests fail with sqlite3 error | Test isolation issue | Check for concurrent test DB writes — each test should use a temp DB |

---

## REST API

DataSmith includes a FastAPI REST API for programmatic dataset generation.

```bash
# Start the API server
uv run uvicorn api:app --host 0.0.0.0 --port 8000

# OpenAPI docs at http://localhost:8000/docs
```

### Quick Start

```bash
# Generate 500 rows of e-commerce data
curl -s http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"domain": "e-commerce", "n_rows": 500}' \
  > data.csv

# Discover schema from natural language
curl -s http://localhost:8000/discover \
  -H "Content-Type: application/json" \
  -d '{"prompt": "patient records with age, diagnosis, lab results"}' \
  | python -m json.tool

# List available domains
curl -s http://localhost:8000/domains | python -m json.tool
```

### Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Health check / version |
| `/generate` | POST | Generate a dataset (returns CSV or JSON) |
| `/generate/batch` | POST | Batched generation for larger datasets |
| `/discover` | POST | Natural language → schema discovery |
| `/domains` | GET | List domains (optional `?q=search`) |
| `/schemas/{domain}` | GET | Get enriched schema for a domain |
| `/rate-limit` | GET | Check current rate limit status |

### Rate Limiting

Both the Streamlit UI and REST API share a per-session/IP rate limiter (default: **10 requests per minute**). The API enforces it on every data route (`/domains`, `/schemas/*`, `/discover`, `/generate`, `/generate/batch`), keyed on client IP. Configurable via environment variables:

| Env Var | Default | Description |
|---------|---------|-------------|
| `DATASMITH_RATE_MAX` | `10` | Max requests per window |
| `DATASMITH_RATE_WINDOW` | `60` | Window in seconds |
| `DATASMITH_CORS_ORIGINS` | _(empty)_ | Comma-separated browser origins allowed to call the API |

Rate limit headers are returned on every API response:
- `X-RateLimit-Limit` — max requests per window
- `X-RateLimit-Remaining` — requests left in current window
- `X-RateLimit-Window` — window duration in seconds

---

## Security Notes

- **Rate limited** — 10 requests/minute per client IP on all data routes to prevent abuse. Configure via `DATASMITH_RATE_MAX` and `DATASMITH_RATE_WINDOW`.
- **No authentication** (optional) — the API has no built-in auth. Add middleware or an API gateway for production use.
- **LLM endpoint guard** — user-supplied `llm_base_url` values must be https (except loopback) and cannot point at private/internal IPs.
- **Request limits** — `domain` (200 chars) and prompt fields (2000 chars) are length-capped; `/generate` accepts at most 100,000 rows per request.
- **LLM keys** — API keys live in environment variables, never in code or session state
- **CSV output** — sanitized against formula injection (cells starting with `=`, `+`, `-`, `@` are prefixed with `'`)
- **AG Grid** — JavaScript execution disabled (`allow_unsafe_jscode=False`)
- **Input validation** — column names are sanitized (alphanumeric + spaces, capped at 128 chars). LLM input is stripped of control characters and isolated in XML tags.

---

## Contributing

### Principles

- **Default to minimal deps.** If stdlib can do it in ≤50 lines, don't add a package.
- **Default to numpy.** scipy is fine where needed. No PyTorch in core (optional `sdv` dep is the exception).
- **Test with edge values**, not just standard cases. A NaN in a probability mask can be a silent bug.
- **One-file changes** are preferred over multi-file refactors for bug fixes.
- **Every fix gets a test.** If it can break, prove it can't break again.

### PR Checklist

- [ ] `uv run pytest` passes
- [ ] `uv run flake8 datasmith/ tests/ --max-line-length=100` passes
- [ ] New functionality has tests covering: normal path, edge values, error state
- [ ] No new dependencies without discussion
- [ ] README unchanged unless behavior changed

### Code Review Focus

Ordered by importance: correctness → edge cases → test coverage → readability → performance → style.

---

## Related resources

- **[Indian Test Data Fixtures](https://github.com/AshayK003/indian-test-data-fixtures)** — checksum-valid synthetic PAN, GSTIN, IFSC, Aadhaar-format and other Indian identifiers (generators, validators & test vectors) when your schemas need format-valid Indian fixtures.

---

## License

**AGPL v3** — free to use, share, and modify. Cannot be used in closed-source commercial products. See [LICENSE](LICENSE).

---

## Support

If DataSmith saves you time or helps your project:

<a href="https://chai4.me/ashaykushwaha003" target="_blank" title="Support ashaykushwaha003 on Chai4Me" style="display:inline-flex;flex-direction:column;align-items:center;justify-content:center;background:#ffffff;padding:8px 32px;border-radius:16px;text-decoration:none;border:1px solid #e5e7eb;box-shadow:0 4px 6px -1px rgba(0,0,0,0.05), 0 2px 4px -2px rgba(0,0,0,0.05);transition:transform 0.2s;"><img src="https://chai4.me/icons/wordmark.png" alt="Chai4Me" style="height:32px;object-fit:contain;"/></a>
