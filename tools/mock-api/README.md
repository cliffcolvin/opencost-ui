# Running the inference UI without a GPU cluster

The mock API serves the inference endpoints from static fixtures, so the
`/inference` page can be developed and reviewed with no cluster, no vLLM, and no GPU.

## Quick start

Two terminals:

```bash
# terminal 1 — the mock API on :9095
npm run mock

# terminal 2 — the UI on :1234, pointed at the mock
npm run serve:mock
```

Then open <http://localhost:1234/inference>.

## Why port 9095 and not 9090

The UI services fall back to `http://localhost:9090/model` when `BASE_URL` is unset. 9090 is also Prometheus's
default port and a common choice for any local metrics endpoint, so it collides often. Rather than fight for it,
`npm run serve:mock` sets `BASE_URL=http://localhost:9095/model`, which parcel inlines at serve time.

If 9095 is taken too:

```bash
PORT=9099 npm run mock
BASE_URL=http://localhost:9099/model npx parcel serve src/index.html --no-cache
```

To find out what is holding a port before killing anything:

```bash
lsof -ti tcp:9095 | xargs ps -p    # see the command first
```

## Scenarios

The interesting part. Switch without restarting, then reload the UI:

| URL | What you see |
| --- | --- |
| <http://localhost:9095/mock/scenario> | which scenario is active, and the full list |
| <http://localhost:9095/mock/scenario/healthy> | three models spanning the capacity bands |
| <http://localhost:9095/mock/scenario/degraded> | **the one worth looking at.** Mixed telemetry |
| <http://localhost:9095/mock/scenario/empty> | no inference workloads, which must not look like a failure |
| <http://localhost:9095/mock/scenario/error500> | server error, the request-failed path |
| <http://localhost:9095/mock/scenario/slow` | 5s delay, the loading state |

Or start in one: `MOCK_SCENARIO=degraded npm run mock`.

### What to check in the degraded scenario

This is where the feature earns its keep, and where a careless implementation would mislead someone into
deleting a healthy deployment. Five rows, each a different kind of gap:

- **bge-large-en-v1.5** — a pooling model (embeddings). It has real cost and **no** capacity consumption. The
  cell must read as not-measured, not `0.0%`. Hover it: the explanation names the pooling mode and deliberately
  never uses the words "waste" or "idle".
- **custom-sglang-model** — an engine with no metric mapping. Cost reported, capacity absent, and the
  explanation names `sglang` so you know why.
- **phi-3-mini** — no engine telemetry matched. Note the banner about the missing `pod_uid` relabel rule; that
  is the response-level diagnostic.
- **llama-3-70b** — capacity is measured, but from KV-cache utilization alone because no batch ceiling was
  observable. The row is annotated "KV-cache only" rather than silently presenting a half-measure as a whole one.
- **whisper-large-v3** — an aggregate where 2 of 5 members were excluded from the derived measures. It says
  "partial coverage: 2 excluded" instead of quietly reporting an average over whatever it happened to have.

Also worth seeing in the healthy scenario: **google/gemma-4-31B** sits at 11% capacity consumed while its host
GPU duty cycle reads 94%. That gap is the entire reason this feature exists. Sorting by idle cost puts it first
even though it is not the most expensive model, because it is the most wasteful one.

And **mistral-7b-instruct** reads 98% consumed at only 22% KV-cache utilization: it is bound by batch slots, not
memory. A view that treated KV utilization as the capacity signal would call this replica idle and recommend
consolidating it into an overload.

## The fixtures are shared with the tests

The mock reads the same files in `__tests__/fixtures/` that the Vitest suite asserts against. That is
deliberate: two sets of mock data would drift, and once they drift the tests stop telling you anything about
what you see in the browser.

Their provenance and limits are documented in `__tests__/fixtures/README.md` — they are hand-built from the
response schema, not captured from a live cluster, so they pin UI behaviour but cannot detect backend schema
drift.

## What the mock is not

- **Not the spec's aggregation implementation.** It contains a ~40-line demo aggregator so drill-down is
  explorable. It mirrors the shape of the cost-weighted rollup but none of its edge cases. Do not read it as a
  reference.
- **Not a substitute for the real API.** It implements two endpoints and ignores most parameters.
