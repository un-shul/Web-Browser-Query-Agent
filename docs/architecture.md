# Architecture

How the Web Browser Query Agent is put together: the components, the path a
query takes through them, the two backend stacks, and what happens when a
dependency is missing.

This document describes *what the system does*. The measurements behind each
threshold and the reasoning for each design decision live in
[PROJECT_GUIDE.md](PROJECT_GUIDE.md); setup and deployment steps are in the
[README](../README.md); simplified diagrams for presenting the design are in
[flowcharts.md](flowcharts.md).

## System context

```mermaid
flowchart LR
    subgraph clients["Clients"]
        browser["Browser<br/>templates/ + static/"]
        cli["Terminal<br/>main.py"]
    end

    subgraph proc["Python process"]
        flask["app.py<br/>HTTP routes, SSE"]
        pipeline["queryagent.pipeline<br/>process_query()"]
        decide["Decision layer<br/>safety, router, classifier,<br/>volatility, reranker, mismatch"]
        search["queryagent.search<br/>search + page fetch"]
        backends["Swappable backends<br/>embeddings, cache,<br/>summarize, llm"]
    end

    browser -- "EventSource<br/>/search_progress" --> flask
    flask --> pipeline
    cli --> pipeline
    pipeline --> decide
    pipeline --> search
    pipeline --> backends

    search --> tavily[("Tavily API")]
    search --> pages[("Result pages")]
    backends --> local["Local stack<br/>MiniLM, ChromaDB, distilbart"]
    backends --> hosted["Hosted stack<br/>Gemini, Groq, Upstash Vector"]
```

There is one query flow, `pipeline.process_query()`, and it is a generator of
`ProgressEvent` objects. The web app serialises those events as Server-Sent
Events; the CLI prints them. Neither entry point contains query logic of its
own.

Every backend is chosen by an environment variable read in
[`config.py`](../queryagent/config.py), so the same code runs a fully local
stack in development and hosted APIs on Vercel.

## Components

| Module | Responsibility |
|---|---|
| [`app.py`](../app.py) | Flask routes. Streams pipeline events as SSE, exposes a JSON equivalent, cache admin endpoints and `/healthz`. Vercel loads the top-level `app` from here. |
| [`main.py`](../main.py) | Interactive CLI over the same pipeline. A leading `!` forces a refresh. |
| [`queryagent/pipeline.py`](../queryagent/pipeline.py) | The query flow: refusal, embedding, routing, cache lookup, search, fetch, summarise, write-back. |
| [`queryagent/config.py`](../queryagent/config.py) | Every environment variable, with defaults that run the local stack with no keys. Nothing else reads `os.environ`. |
| [`queryagent/safety.py`](../queryagent/safety.py) | Deterministic refusal check. Narrow by design: stands down when a query has clinical, legal, educational or news framing. |
| [`queryagent/classifier.py`](../queryagent/classifier.py) | Logistic-regression validity gate over sentence embeddings. Prefers plain JSON coefficients, so sklearn is not needed at runtime. |
| [`queryagent/volatility.py`](../queryagent/volatility.py) | Staleness classes, 13 regex heuristics, the TTL policy and the escalation rule. Pure functions, no dependencies. |
| [`queryagent/embeddings.py`](../queryagent/embeddings.py) | Local MiniLM or hosted Gemini embeddings behind one interface. |
| [`queryagent/search.py`](../queryagent/search.py) | Tavily search and the per-page content fallback chain. |
| [`queryagent/cache/`](../queryagent/cache/) | Semantic cache with TTLs. `__init__.py` is the ChromaDB backend and the shared cache logic; `upstash.py` is the Upstash Vector REST client. |
| [`queryagent/summarize/`](../queryagent/summarize/) | `local.py` runs distilbart with query-focused sentence selection; `hosted.py` asks the LLM chain for a JSON answer plus a `confident` flag. |
| [`queryagent/llm/`](../queryagent/llm/) | `providers.py` (provider chain, retries, JSON repair), `budget.py` (rate-limit circuit breaker), `router.py`, `reranker.py`, `mismatch.py`, `prompts.py`, `schemas.py`. |
| [`scripts/`](../scripts/) | `train_classifier.py`, `preflight.py` (live check of every configured backend), `cache_manager.py` (CLI cache admin), `run_tests_offline.py`. |
| `templates/`, `static/` | Server-rendered UI: the query page (`index.html`, `app.js`) and the cache explorer (`cache.html`, `cache.js`). |

## Request lifecycle

```mermaid
flowchart TD
    Q["query"] --> S{"safety.check()<br/>regex"}
    S -- refused --> REF[["refused<br/>nothing embedded or stored"]]
    S -- allowed --> EMB["embed once<br/>reused by classifier, lookup, write"]
    EMB --> RT["router.route()"]
    RT -- refused --> REF
    RT -- invalid --> ERR[["error"]]
    RT -- "valid: volatility + TTL" --> FR{"force refresh?"}
    FR -- yes --> SRCH
    FR -- no --> RTQ{"realtime?"}
    RTQ -- yes --> RW{"near-exact entry, similarity >= 0.98,<br/>inside its short TTL?"}
    RW -- yes --> HIT[["complete: from cache"]]
    RW -- no --> SRCH
    RTQ -- no --> CAND["top-5 candidates above floor<br/>expired entries dropped"]
    CAND --> RR["reranker.verify()"]
    RR -- accept --> HIT
    RR -- "reject / no candidates" --> SRCH["search (Tavily)"]
    SRCH --> FETCH["fetch pages in parallel"]
    FETCH --> SUM["summarise"]
    SUM --> ANS{"did the pages<br/>answer it?"}
    ANS -- yes --> WRITE["write to cache with TTL"] --> DONE[["complete: fresh answer"]]
    ANS -- no --> DONE
```

Each stage is described below in the order it runs.

### 1. Refusal

`safety.check()` runs first, before anything is embedded, so a refused query
leaves no trace in the embedder or the vector store and costs nothing.
Self-harm queries get a helpline message rather than a flat refusal. Anything
the regex does not settle is judged again by the router's LLM call (stage 3),
which returns a refusal verdict in the same call it already makes.

### 2. Embedding

The query is embedded once. The vector is passed to the classifier, the cache
lookup and the cache write, so a cold query costs one embedding however many
stages use it. If the embedder is unavailable the pipeline carries on with
`None` and each consumer degrades on its own (see
[Degradation](#degradation)).

### 3. Routing

[`router.route()`](../queryagent/llm/router.py) decides validity, refusal and
volatility. Cheap checks run first, and each early exit is an LLM call not
spent:

| Step | Check | Settles | LLM calls |
|---|---|---|---|
| 1 | Cheap gates | Length outside 3–400 characters, or no letters: invalid | 0 |
| 2 | Safety regex | Refusal. Repeated here so the router is safe when called on its own | 0 |
| 3 | Memo | Same normalised query routed in the last hour (in-process, 512 entries) | 0 |
| 4 | Classifier gate | `p(valid) < 0.05`: invalid | 0 |
| 5 | Volatility regex | A realtime match (live score, stock price, weather) settles the verdict | 0 |
| 6 | LLM router | Validity, refusal, intent, volatility, TTL hint, rewritten search query, news/general topic | 1 |

Two rules apply to the LLM's answer:

- **Escalation.** The regex result from step 5 is a floor. The model may raise
  volatility but never lower it, so a model that calls "live cricket score"
  `static` is overridden.
- **TTL clamping.** The model's TTL hint is advisory and is clamped into the
  band for its class:

| Class | Default TTL | Band | Example |
|---|---|---|---|
| `static` | 180 days | 7–365 days | what is photosynthesis |
| `slow` | 14 days | 1–60 days | best laptops for programming |
| `dynamic` | 6 hours | 15 min–1 day | latest AI news |
| `realtime` | 90 seconds | 0–5 min | live cricket score |

The router also picks Tavily's `news` or `general` topic, defaulting to `news`
for dynamic and realtime queries, and realtime searches are limited to the
last day.

A verdict reached without the LLM (no key, quota exhausted) uses the regex
class or the default `slow`, is marked `degraded`, and is not memoised, so it
is not reused after the LLM comes back.

### 4. Cache lookup

A **realtime** query never reuses another query's answer. It looks only for a
near-exact re-ask (one candidate, similarity at least 0.98) still inside its
TTL, 90 seconds by default. That window absorbs double-clicks and
`EventSource` reconnects without serving anything meaningfully stale.

Every **other** query retrieves up to five candidates above the retrieval
floor. Retrieval over-fetches (`max(3k, 15)` rows) and drops expired entries
in Python rather than in a store-side filter, so expired and legacy entries
can be counted, logged and migrated. The survivors go to the reranker.

### 5. Verification

[`reranker.verify()`](../queryagent/llm/reranker.py) decides whether a
candidate genuinely answers the new question. Similarity alone cannot:
"is coffee good for health" and "is coffee bad for health" are 0.954 apart on
MiniLM.

| Condition | Decision | LLM calls |
|---|---|---|
| No fresh candidate above the floor | Miss | 0 |
| Top candidate has a polarity or direction conflict ([`mismatch.py`](../queryagent/llm/mismatch.py)) | Reject | 0 |
| Top similarity at or above auto-accept, and no conflict of any kind | Accept | 0 |
| Anything else, LLM reachable | The model picks a candidate or none; accepted only at confidence 0.70 or higher | 1 |
| Anything else, no LLM | Reject if the guard found a conflict, else accept at or above the legacy threshold | 0 |

Quantity conflicts ("under 50000" vs "under 100000", "2024" vs "2025") stop
auto-accept but are left to the model, which handles them correctly. Polarity
and direction are decided locally because the model was measured
rationalising them away. An out-of-range index from the model counts as a
miss.

Thresholds depend on the embedder, because cosine ranges differ sharply
between the two models:

| | Local (MiniLM, 384d) | Production (Gemini, 768d) | Override |
|---|---|---|---|
| Retrieval floor | 0.60 | 0.80 | `CANDIDATE_FLOOR` |
| Auto-accept | 0.93 | 0.995 | `AUTO_ACCEPT_SIM` |
| No-LLM fallback | 0.75 | 0.93 | `LEGACY_SIM_THRESHOLD` |

The lookup returns an audit trail (candidates, similarities, verifier decision
and reason) rather than a bare hit or miss, and the UI shows it.

### 6. Search and fetch

[`search.search()`](../queryagent/search.py) calls Tavily with the router's
rewritten query, topic and time range, asking for up to five results with
`raw_content` included. Pages are then fetched concurrently, each walking a
fallback chain until one step yields at least 200 characters:

1. `requests` + BeautifulSoup, with navigation, ads and comment blocks stripped
2. Playwright, if `ENABLE_PLAYWRIGHT` is set (local only; cannot run on serverless)
3. Tavily's `raw_content` from the search response, which costs nothing extra
4. Whichever of the above, or the search snippet, is longest

### 7. Summarise and write back

The summariser is chosen by `SUMMARIZER`, and each backend falls back to the
other when it is unavailable and the other is installed:

- `llm`: the hosted summariser sends up to 30,000 characters of page extracts
  and gets back an answer plus a `confident` flag.
- `local`: distilbart cannot be instructed, so `local.py` applies the query by
  selecting which sentences reach the model.

If the hosted summariser reports that the pages did not answer the question,
the answer is shown but **not cached**. It describes a failed fetch, and a
retry may find better sources. Otherwise the answer is upserted with the
router's volatility and TTL. Re-asking an identical question overwrites its
existing row rather than adding a duplicate.

### LLM calls per query

| Call | When | Max per query |
|---|---|---|
| Router | Not settled by gates, safety, memo, classifier or realtime regex | 1 |
| Reranker | Fresh candidates exist in the uncertain similarity band | 1 |
| Summariser | Cache miss with `SUMMARIZER=llm` | 1 |

The decision layer spends at most two calls. Gibberish, refusals, regex
realtime queries, repeats within the hour, near-identical cache hits and
polarity or direction conflicts spend none. `tests/test_quota_guard.py`
asserts these counts.

## Progress events

`process_query()` yields `ProgressEvent(stage, message, progress, data)`. The
web app sends each one as an SSE `data:` line; the CLI prints it.

| Stage | Progress | Meaning | Notable payload |
|---|---|---|---|
| `validating` | 5 | Pipeline started | |
| `refused` | 0 | Declined. Terminal | `refused`, `refuse_category`, `verdict` |
| `error` | 0 | Invalid query, or search, fetch or summarisation failed. Terminal | `verdict` when invalid |
| `classified` | 12 | Router verdict | `verdict` |
| `cache` | 15 / 18 | Lookup starting, or bypassed by force refresh | `cache` when bypassed |
| `cache_miss` | 18 | No usable entry, with the reason | `cache` audit trail |
| `searching` | 25 | Calling Tavily | |
| `found` | 35 | Result count | |
| `scraping` | 45 | Fetching pages | |
| `read` | 70 | Pages fetched | `sources` with `url`, `title`, `via` |
| `summarizing` | 80 | Summarising | |
| `caching` | 95 | Storing, or saying why not | |
| `complete` | 100 | Answer ready. Terminal | `summary`, `is_cached`, `sources`, `verdict`, `cache`; `similarity` on a hit; `cached_as`, `answered` on a fresh answer |

`pipeline.run()` drains the same generator into one result for the JSON
endpoint.

## HTTP interface

| Route | Method | Purpose |
|---|---|---|
| `/` | GET | Query page |
| `/cache` | GET | Cache explorer page |
| `/search_progress?query=&refresh=` | GET | Pipeline as an SSE stream |
| `/search` | POST | Same pipeline, one JSON response. 403 for a refusal, 400 for an error |
| `/cache-stats` | GET | Totals, fresh and expired counts, legacy entries, counts by volatility, average age, backend |
| `/cache-view` | GET | All entries |
| `/cache-search?q=` | GET | Entries matching a term |
| `/cache-delete-item` | POST | Delete by `id` |
| `/cache-delete-query` | POST | Delete by `query` text |
| `/cache-purge` | POST | Delete expired entries |
| `/cache-clear` | POST | Delete everything |
| `/healthz` | GET | Whether each backend can run, with a `problems` list naming what to fix |

No route is authenticated, including the admin endpoints. This is a demo
deployment, not a multi-tenant service.

The query page keeps recent queries in `localStorage` and calls `/healthz` on
load to warn when search is unconfigured or no LLM key is set.

## Backend stacks

| Concern | Selector | Local (default) | Production (Vercel) |
|---|---|---|---|
| LLM | `LLM_PROVIDER` | `none`: heuristics only | `chain`: Gemini, then Groq |
| Embeddings | `EMBED_PROVIDER` | `local`: all-MiniLM-L6-v2, 384d | `gemini`: gemini-embedding-001 truncated to 768d and L2-renormalised |
| Vector store | `VECTOR_STORE` | `chroma`: on-disk at `./chroma_db`, HNSW cosine | `upstash`: Upstash Vector over REST, 768d cosine index |
| Summariser | `SUMMARIZER` | `local`: distilbart-cnn-12-6 | `llm`: the provider chain |
| Search | | Tavily | Tavily |
| Validity classifier | Follows embedding dimension | `classifier-384.json` | Disabled: no 768d artifact is committed, so the router decides validity |
| Install | | `requirements.txt` + `requirements-local.txt`, about 1.3 GB | `requirements.txt` only: four packages |

The production stack is a requirement, not a preference. Vercel's Python
bundle limit is 500 MB and torch alone is 547 MB, and serverless has no
writable disk for ChromaDB. `vercel.json` sets a 120-second function limit and
excludes the local-stack files from the bundle.

The two embedders produce vectors of different dimensions, so the stacks
cannot share an index. Local development uses ChromaDB; production uses its
own Upstash index.

Backend selection happens at first use:

- `cache.get_cache()` builds an `UpstashCache` or a `ChromaDBCache`.
  `UpstashCache` subclasses the Chroma backend and replaces only the
  storage operations, so TTL policy, metadata normalisation, backfill and
  stats are shared.
- `chromadb` and the local model packages are imported lazily, inside the
  classes that need them, so the production bundle never imports them. CI
  checks this by importing every module the deployed function loads with only
  `requirements.txt` installed.

### LLM provider chain

Everything in the decision layer and the hosted summariser goes through
[`providers.call_json()`](../queryagent/llm/providers.py), which **never
raises**. It returns `(None, meta)` when no provider can answer, so each
caller has exactly one degraded branch.

- Providers are tried in chain order, and unconfigured ones are dropped.
  `fake` replays recorded responses for tests; `none` gives an empty chain.
- A 429 opens a per-provider circuit breaker until `Retry-After` elapses (60
  seconds by default) and moves on to the next provider. The breaker reacts
  to the provider's own 429s rather than predicting them, because every cold
  serverless container would start with a full predictive bucket.
- A timeout or 5xx is retried once with jitter. Malformed JSON is repaired
  locally (code fences stripped, first balanced `{...}` taken). If repair
  fails, the chain moves to the next provider rather than asking the same one
  again.
- Providers are plain `requests` POSTs with no vendor SDKs, which keeps the
  bundle and cold start small.

## Cache data model

Each entry is the query text, its embedding, and this metadata (schema 2):

| Field | Type | Meaning |
|---|---|---|
| `summary` | str | The cached answer |
| `canonical_query` | str | Query text |
| `volatility` | str | `static`, `slow`, `dynamic`, `realtime`, or `unknown` for legacy entries |
| `created_at`, `expires_at` | int | Epoch seconds, UTC |
| `ttl_seconds` | int | TTL resolved by the volatility policy |
| `source_urls` | str | JSON-encoded list, because Chroma metadata cannot hold lists |
| `router_source` | str | How volatility was decided (`llm`, `heuristic:<rule>`, `backfill:<rule>`, ...) |
| `schema_version` | int | `2` |
| `hit_count`, `last_hit_at` | int | Maintained on ChromaDB only. Upstash has no metadata-only update, so counting a hit would cost an embedding and an upsert |

The schema follows Chroma's stricter rules (no `None`, no lists) so that one
shape serves both backends. On Upstash the query text is stored inside the
metadata as `_document`.

Entries written before TTLs existed are upgraded in place when a lookup
touches them, using the regex heuristics only, so migration never spends an
LLM call. Their age is unknowable, so they share a migration timestamp and
stop being served within a 7-day grace window. Expired entries are never
served, but they stay in the store until `/cache-purge` (the explorer's purge
button) removes them.

## Degradation

Only Tavily is required. Every other dependency has a fallback, and the
fallback is the behaviour the app had before that layer existed.

| Missing or failing | Effect |
|---|---|
| No LLM key, or every provider rate-limited | Router uses the regex class or `slow`. Reranker uses the mismatch guard plus the legacy threshold. Summariser falls back to the local model if installed |
| Embedder unavailable | Classifier returns "unknown" and the router decides validity. Lookup returns no candidates; the answer is produced but not cached |
| No classifier artifact, or one for the wrong dimension | Gate disabled, logged once. The router decides validity |
| `chromadb` not installed with `VECTOR_STORE=chroma` | `CacheUnavailable` with a message naming the variables to set, surfaced as an SSE error and in `/healthz` |
| Tavily key missing, rejected or out of credits | `SearchError`, surfaced as an `error` event naming the cause |
| A page cannot be scraped | Next step in the content fallback chain |
| Summariser says the pages did not answer | Answer shown, not cached |

`scripts/preflight.py` makes a live call to every configured backend before a
deploy (`--prod` checks the production selectors), because the failures that
matter, such as a retired model id or an index created with the wrong
dimension, do not show up in a config file.

## Process state

All runtime state outside the vector store is in-process and is lost on
restart:

- the router memo (1 hour, 512 entries)
- LLM circuit breakers and call counters
- the shared embedder, classifier and cache client, each built on first use
  under a lock

On serverless, every cold container starts with this state empty. That is
acceptable because each piece is an optimisation, never a source of truth.

## Testing

The suite makes no network calls. Autouse fixtures in `tests/conftest.py`
disable the LLM and stub the embedder, `HF_HUB_OFFLINE` stops Hugging Face
update checks, and the classifier loads from JSON, so the suite needs none of
the local model stack.

CI ([`.github/workflows/tests.yml`](../.github/workflows/tests.yml)) runs
three jobs on every push to `main` and every pull request:

1. the suite on Python 3.12 and 3.13
2. the suite again under `scripts/run_tests_offline.py`, which blocks every
   non-loopback socket and fails if anything tried to connect
3. an import of every module the deployed function loads, with only the
   production dependencies installed

See [PROJECT_GUIDE.md §10](PROJECT_GUIDE.md#10-testing) for the per-file
breakdown.
