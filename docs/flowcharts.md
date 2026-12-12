# Presentation Flowcharts

Diagrams for explaining the design in a talk or an interview, each followed by
the engineering choice behind it. They simplify on purpose. The complete
request flow is in [architecture.md](architecture.md), and the measurements
behind every number are in [PROJECT_GUIDE.md](PROJECT_GUIDE.md#6-the-measurements).

## 1. The 30-second version

```mermaid
flowchart LR
    Q["Question"] --> A{"Should we<br/>answer it?"}
    A -- no --> D["Decline,<br/>store nothing"]
    A -- yes --> B["How fast does<br/>the answer go stale?"]
    B --> C{"Is a cached answer<br/>still fresh, and for the<br/>same question?"}
    C -- yes --> H["Serve from cache"]
    C -- no --> S["Search, read five<br/>pages, summarise"]
    S --> T["Store with a TTL<br/>for its staleness class"]
```

- The search, scraping and summarising are plumbing. The project is the
  decision in the middle: when reusing an old answer is actually safe.
- Two things must hold. The answer must not have expired, and the cached
  question must genuinely be the same question.
- A cold query takes about 14.4 s and a cache hit about 5.6 s. Most of a cold
  query's time goes on fetching the five pages.

## 2. Why similarity is not enough

```mermaid
flowchart TD
    C{"Fresh candidates<br/>above the floor?"} -- no --> MISS["Search fresh"]
    C -- yes --> P{"Polarity or direction<br/>conflict with the top one?"}
    P -- yes --> R1["Reject, 0 calls<br/>coffee good vs bad: 0.954<br/>delhi to mumbai vs reverse: 0.997"]
    P -- no --> H{"Similarity at least 0.93,<br/>and no number changed?"}
    H -- yes --> A1["Accept, 0 calls<br/>re-asks, casing, punctuation"]
    H -- no --> L["LLM verifier, 1 call<br/>2024 vs 2025 results: 0.914<br/>under 50000 vs 100000: 0.867"]
    L -- "picks a candidate,<br/>confidence at least 0.70" --> A2["Accept"]
    L -- otherwise --> MISS
```

- Embeddings separate different entities well ("capital of France" vs
  "Italy" is 0.464) but barely see polarity, direction or quantity. Those pairs
  sit above any threshold a cache would sensibly use.
- Retrieval keeps a low floor (0.60) for recall, and acceptance moves to the
  verifier.
- Polarity and direction are decided locally because the verifier was
  measured accepting them anyway. It reasoned that a health overview "covers
  both risks and benefits". Quantity stays the model's call, because it gets
  those right.
- The costs are asymmetric. A wrong rejection costs one web search; a wrong
  acceptance answers a different question.
- Benchmark: 11 of 11 near-miss lookups correct, using 4 LLM calls.
- The numbers shown are for MiniLM. With Gemini embeddings the floor is 0.80
  and auto-accept is 0.995, because cosine ranges differ that much between
  models.

## 3. Volatility: the regex can raise it, never lower it

```mermaid
flowchart LR
    Q["query"] --> RX["13 regex rules"] --> F["floor<br/>e.g. realtime"]
    Q --> LLM["router LLM"] --> V["proposal<br/>e.g. static"]
    F --> E{"escalate():<br/>take the more<br/>volatile of the two"}
    V --> E
    E --> T["clamp the model's TTL<br/>hint into the class band"]
    T --> TTL["realtime 90 s<br/>dynamic 6 h<br/>slow 14 d<br/>static 180 d"]
```

- The worst failure, a model labelling "live cricket score" as static, is
  structurally impossible rather than merely unlikely.
- The model's TTL is advisory. Models are inconsistent at arithmetic, and this
  number decides whether stale answers get served.
- Realtime gets 90 seconds, not zero, so a double-click or an `EventSource`
  reconnect does not trigger a second full search.
- A realtime query never reuses another question's answer, however similar.
  Only its own near-exact re-ask can serve it.

## 4. Where each query exits, and what it costs

```mermaid
flowchart TD
    Q["query"] --> R{"refusal regex"}
    R -- match --> X0["declined: 0 calls"]
    R -- pass --> G{"length and letters"}
    G -- fail --> X1["invalid: 0 calls"]
    G -- pass --> M{"routed in the<br/>last hour?"}
    M -- yes --> X2["reuse verdict: 0 calls"]
    M -- no --> LR{"classifier:<br/>p(valid) below 0.05?"}
    LR -- yes --> X3["invalid: 0 calls"]
    LR -- no --> RX{"realtime regex?"}
    RX -- yes --> X4["realtime: 0 calls"]
    RX -- no --> LLM["router: 1 call"]
```

- Everything above the router exists to keep LLM calls off the common paths.
- One call is the normal case. Measured on a realistic 16-query mix: 11 calls,
  0.69 per query.
- The ceiling is two decision calls (router plus verifier). In production a
  cache miss adds one summarisation call.
- `tests/test_quota_guard.py` asserts the exact count for each query class, so
  a refactor cannot quietly move work onto the model.

## 5. Refusal: narrow on purpose

```mermaid
flowchart TD
    Q["query"] --> A{"self-harm methods, minors,<br/>weapon or drug instructions?"}
    A -- yes --> REF["refuse<br/>self-harm gets a helpline"]
    A -- no --> E{"a request for<br/>explicit material?"}
    E -- no --> RT["router judges the rest,<br/>in the call it already makes"]
    E -- yes --> C{"clinical, legal, news or<br/>educational framing?"}
    C -- yes --> RT
    C -- no --> REF
```

- The design constraint is false positives, not coverage. "Breast cancer
  symptoms", "how does HIV spread" and "civilian casualties in Gaza" must be
  answered.
- The regex runs before anything is embedded, so a refused query leaves no
  trace and costs nothing. The router's refusal verdict rides in the call it
  already makes, so the LLM layer adds no request.
- Measured: 23 legitimate queries answered, 14 refusals caught. The layers
  complement each other: some phrasings pass the regex and are caught by the
  router.
- A refusal is not an error. It returns 403 rather than 400, has its own
  progress stage and warning styling, and the refused text is not logged.

## 6. Two stacks, one codebase

```mermaid
flowchart TB
    code["Same code: queryagent/"] --> env{"Four selectors<br/>LLM_PROVIDER, EMBED_PROVIDER,<br/>VECTOR_STORE, SUMMARIZER"}
    env -- defaults --> local["Local<br/>MiniLM 384d, ChromaDB on disk,<br/>distilbart, no LLM<br/>about 1.3 GB installed"]
    env -- "production values" --> prod["Vercel<br/>Gemini 768d, Upstash Vector,<br/>Gemini then Groq, LLM summaries<br/>4 packages"]
```

- Production is a requirement, not a preference. Torch alone is 547 MB against
  Vercel's 500 MB bundle limit, and serverless has no writable disk for
  ChromaDB.
- The two embedders produce different dimensions, so each stack has its own
  index and its own thresholds.
- A fresh clone needs no keys at all beyond Tavily, because every default is
  the local stack.
- CI imports every deployed module with only the production dependencies
  installed. That is how the first deployment failed: one top-level import.

## 7. Nothing hard-depends on an LLM

```mermaid
flowchart LR
    subgraph up["LLM reachable"]
        r1["router decides<br/>validity and volatility"]
        v1["verifier judges<br/>borderline matches"]
        s1["LLM writes the summary"]
    end
    subgraph down["No key, or every provider rate-limited"]
        r2["regex class,<br/>else slow"]
        v2["mismatch guard plus<br/>a fixed threshold"]
        s2["distilbart, if installed"]
    end
    r1 -. falls back to .-> r2
    v1 -. falls back to .-> v2
    s1 -. falls back to .-> s2
```

- Every LLM request goes through `call_json`, which never raises. Each caller
  writes exactly one degraded branch.
- A 429 opens a per-provider circuit breaker until `Retry-After` and the chain
  moves on, Gemini to Groq. The breaker reacts to real 429s, because every
  cold serverless container would start with a full predictive bucket.
- A degraded verdict is not memoised, so it is not reused after the LLM comes
  back.
- The fallback is exactly how the app behaved before the LLM layers existed,
  so degraded mode is never worse than the original.

## 8. Live progress

```mermaid
sequenceDiagram
    participant B as Browser (app.js)
    participant F as Flask /search_progress
    participant P as pipeline.process_query()
    B->>F: EventSource GET with the query
    F->>P: iterate the generator
    loop each stage
        P-->>F: ProgressEvent
        F-->>B: SSE data line with stage, message, progress
    end
    Note over B: closes on complete, error or refused
```

- One generator feeds the web app, the JSON endpoint and the CLI. The logic
  used to exist in three copies.
- Server-Sent Events rather than WebSockets, because progress only flows one
  way and the browser's `EventSource` needs no library.
- The stream disables proxy buffering (`X-Accel-Buffering: no`) so stages
  arrive as they happen rather than all at the end.
