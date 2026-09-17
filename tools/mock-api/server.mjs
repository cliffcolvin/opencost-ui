#!/usr/bin/env node
/**
 * Mock OpenCost inference API, for developing the UI without a GPU cluster.
 *
 * It serves the SAME fixtures the Vitest suite uses (`__tests__/fixtures/`), on
 * purpose. Two sets of mock data would drift, and the moment they drift the
 * tests stop telling you anything about what you see in the browser.
 *
 * Usage:
 *   npm run mock                       # listens on 9090, the port the UI expects
 *   PORT=9099 npm run mock             # different port
 *   MOCK_SCENARIO=degraded npm run mock
 *
 * Scenarios can also be switched at runtime without a restart, which is the
 * point of the control endpoint: open it in a browser tab, then reload the UI.
 *
 *   http://localhost:9090/mock/scenario            # what is active, and the options
 *   http://localhost:9090/mock/scenario/degraded   # switch
 *   http://localhost:9090/mock/scenario/healthy
 *
 * Zero dependencies: node:http and node:fs only, so `npm run mock` works
 * immediately after install and adds nothing to the dependency tree.
 */

import { createServer } from 'node:http';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const fixtures = join(here, '..', '..', '__tests__', 'fixtures');

const load = (name) => JSON.parse(readFileSync(join(fixtures, name), 'utf8'));

const DATA = {
  totalModel: load('inferenceCost-total-model.json'),
  totalEngine: load('inferenceCost-total-engine.json'),
  timeseries: load('inferenceCost-timeseries-day.json'),
  degraded: load('inferenceCost-degraded.json'),
  badRequest: load('inferenceCost-400.json'),
};

const SCENARIOS = {
  healthy: 'Three models spanning the capacity bands, all derived fields present.',
  degraded:
    'Mixed telemetry: a pooling model, an unsupported engine, missing telemetry, ' +
    'no batch denominator, and a partial-coverage aggregate. Nothing here should render as a numeric zero.',
  empty: 'No inference workloads at all. Distinct from a failed request.',
  error500: 'Server error, to exercise the request-failed path.',
  slow: 'Responses delayed 5s, to exercise the loading state and request supersession.',
};

let scenario = process.env.MOCK_SCENARIO && SCENARIOS[process.env.MOCK_SCENARIO]
  ? process.env.MOCK_SCENARIO
  : 'healthy';

// 9095, not 9090.
//
// 9090 is what the UI services fall back to, but it is also Prometheus's default
// and a common choice for any local metrics endpoint, so colliding with
// unrelated tooling is likely. The UI is pointed here explicitly through
// BASE_URL instead, which parcel inlines at serve time. See tools/mock-api/README.md.
const PORT = Number(process.env.PORT || 9095);

// ---------------------------------------------------------------------------
// A small demo aggregator.
//
// This is NOT the spec's aggregation implementation and must not be mistaken for
// it. It exists so drill-down is explorable in the browser: group by a dimension,
// sum the additive fields, and cost-weight capacity consumption, which mirrors
// the shape of Requirements 6.4 and 6.5 without any of their edge-case handling.
//
// Entries whose capacityConsumption is absent are excluded from the weighting and
// counted, which is the one edge case worth reproducing here, because it is what
// drives the partial-coverage indicator in the UI.
// ---------------------------------------------------------------------------
function aggregate(entries, dimension) {
  const groups = new Map();

  for (const entry of entries) {
    const props = entry.properties || {};
    const key = props[dimension] || '__unallocated__';

    if (!groups.has(key)) {
      groups.set(key, []);
    }
    groups.get(key).push(entry);
  }

  const out = {};
  for (const [key, members] of groups) {
    if (members.length === 1) {
      out[key] = members[0];
      continue;
    }

    const sum = (pick) => members.reduce((acc, m) => acc + (pick(m) || 0), 0);
    const totalCost = sum((m) => m.totalCost);

    const reportable = members.filter((m) => m.efficiency?.capacityConsumption != null);
    const weightTotal = reportable.reduce((acc, m) => acc + (m.totalCost || 0), 0);
    const weighted =
      weightTotal > 0
        ? reportable.reduce((acc, m) => acc + m.efficiency.capacityConsumption * m.totalCost, 0) / weightTotal
        : reportable.length > 0
          ? reportable.reduce((acc, m) => acc + m.efficiency.capacityConsumption, 0) / reportable.length
          : null;

    const excluded = members.length - reportable.length;

    out[key] = {
      properties: { ...members[0].properties, [dimension]: key },
      window: members[0].window,
      costBasis: members[0].costBasis,
      totalCost,
      promptTokens: sum((m) => m.promptTokens),
      generationTokens: sum((m) => m.generationTokens),
      totalTokens: sum((m) => m.totalTokens),
      // Recomputed from the summed numerator and denominator, never averaged.
      costPerMillionTokens: sum((m) => m.totalTokens) > 0
        ? (totalCost / sum((m) => m.totalTokens)) * 1e6
        : 0,
      granularity: members[0].granularity,
      replicaCount: sum((m) => m.replicaCount || 1),
      measurementAvailability: reportable.length > 0 ? 'available' : members[0].measurementAvailability,
      ...(excluded > 0 ? { excludedMemberCount: excluded } : {}),
      saturation: members[0].saturation,
      efficiency:
        weighted == null
          ? { batchCeilingConfidence: 'unknown' }
          : {
              capacityConsumption: weighted,
              headroom: 1 - weighted,
              bindingConstraint: members[0].efficiency?.bindingConstraint,
              consumedCost: totalCost * weighted,
              idleCost: totalCost * (1 - weighted),
            },
    };
  }

  return out;
}

function matchesFilter(entry, filter) {
  if (!filter) return true;

  // Same grammar the spec settles on: AND across terms, exact equality, at most
  // one surrounding pair of double quotes stripped, metacharacters literal.
  return filter.split('+').every((term) => {
    const idx = term.indexOf(':');
    if (idx < 0) return true;

    const dim = term.slice(0, idx);
    let value = term.slice(idx + 1);
    if (value.startsWith('"') && value.endsWith('"')) {
      value = value.slice(1, -1);
    }
    return (entry.properties || {})[dim] === value;
  });
}

function totalPayload(params) {
  const granularity = params.granularity || 'model';
  const source = granularity === 'engine' ? DATA.totalEngine : DATA.totalModel;
  const base = scenario === 'degraded' ? DATA.degraded : source;

  let entries = Object.values(base.data.inferenceCosts);
  entries = entries.filter((e) => matchesFilter(e, params.filter));

  const aggregateBy = params.aggregate;
  const dimensionMap = {
    model_name: 'modelName',
    namespace: 'namespace',
    cluster: 'cluster',
    pod: 'pod',
    controller: 'controller',
    node: 'node',
  };

  let inferenceCosts;
  if (aggregateBy && dimensionMap[aggregateBy]) {
    inferenceCosts = aggregate(entries, dimensionMap[aggregateBy]);
  } else {
    inferenceCosts = Object.fromEntries(
      entries.map((e) => {
        const p = e.properties || {};
        const key = p.podUid ? `${p.podUid}/${p.engineIndex ?? '0'}` : `${p.modelName}/${p.namespace}`;
        return [key, e];
      }),
    );
  }

  return {
    code: 200,
    data: {
      window: base.data.window,
      ...(base.data.diagnostics ? { diagnostics: base.data.diagnostics } : {}),
      inferenceCosts,
      truncation: { returnedEntries: Object.keys(inferenceCosts).length, omittedEntries: 0 },
    },
  };
}

const send = (res, status, body) => {
  const payload = JSON.stringify(body, null, 2);
  res.writeHead(status, {
    'Content-Type': 'application/json',
    'Content-Length': Buffer.byteLength(payload),
    // The UI dev server and this mock are different origins, so without CORS
    // every request fails before it reaches any of the code under development.
    'Access-Control-Allow-Origin': '*',
    'Access-Control-Allow-Headers': '*',
    'Access-Control-Allow-Methods': 'GET,OPTIONS',
  });
  res.end(payload);
};

const server = createServer(async (req, res) => {
  const url = new URL(req.url, `http://localhost:${PORT}`);
  const params = Object.fromEntries(url.searchParams.entries());

  // Strip the /model prefix nginx adds in production, so the same mock serves
  // both the proxied and the direct shape.
  const path = url.pathname.replace(/^\/model/, '') || '/';

  if (req.method === 'OPTIONS') {
    res.writeHead(204, {
      'Access-Control-Allow-Origin': '*',
      'Access-Control-Allow-Headers': '*',
      'Access-Control-Allow-Methods': 'GET,OPTIONS',
    });
    return res.end();
  }

  console.log(`${req.method} ${url.pathname}${url.search}  [scenario=${scenario}]`);

  // --- scenario control ---
  if (path === '/mock/scenario') {
    return send(res, 200, { active: scenario, options: SCENARIOS });
  }
  const switching = path.match(/^\/mock\/scenario\/(\w+)$/);
  if (switching) {
    const next = switching[1];
    if (!SCENARIOS[next]) {
      return send(res, 400, { error: `unknown scenario "${next}"`, options: Object.keys(SCENARIOS) });
    }
    scenario = next;
    console.log(`\n  scenario -> ${scenario}\n  ${SCENARIOS[scenario]}\n  Reload the UI to see it.\n`);
    return send(res, 200, { active: scenario, description: SCENARIOS[scenario] });
  }

  // --- healthz, so this can stand in for the real backend ---
  if (path === '/healthz') {
    return send(res, 200, { status: 'ok' });
  }

  const isInference = path === '/inferenceCost/total' || path === '/inferenceCost/timeseries';
  if (!isInference) {
    return send(res, 404, { code: 404, message: `mock API does not implement ${path}` });
  }

  if (scenario === 'slow') {
    await new Promise((r) => setTimeout(r, 5000));
  }
  if (scenario === 'error500') {
    return send(res, 500, { code: 500, message: 'mock scenario: internal server error' });
  }

  // A genuinely unsupported dimension returns the real 400 body, so the UI's
  // message-passthrough path can be exercised by hand.
  const supported = [
    'model_name', 'model_version', 'namespace', 'cluster', 'pod', 'controller',
    'controller_kind', 'container', 'workload_type', 'node', 'gpu_uuid', 'engine',
  ];
  if (params.aggregate && !supported.includes(params.aggregate) && !params.aggregate.startsWith('label:')) {
    return send(res, 400, DATA.badRequest);
  }

  if (path === '/inferenceCost/timeseries') {
    if (scenario === 'empty') {
      return send(res, 200, { code: 200, data: { window: DATA.timeseries.data.window, inferenceCostSets: [] } });
    }
    return send(res, 200, DATA.timeseries);
  }

  if (scenario === 'empty') {
    return send(res, 200, {
      code: 200,
      data: {
        window: DATA.totalModel.data.window,
        inferenceCosts: {},
        truncation: { returnedEntries: 0, omittedEntries: 0 },
      },
    });
  }

  return send(res, 200, totalPayload(params));
});

// A dev tool that gets started and stopped repeatedly will hit an occupied port
// often. An unhandled 'error' event dumps a 20-line stack trace that buries the
// one fact worth knowing, so say it plainly instead.
server.on('error', (err) => {
  if (err.code === 'EADDRINUSE') {
    console.error(
      `\n  Port ${PORT} is already in use.\n\n` +
        `  Something else is listening there, quite possibly an earlier mock that was not stopped.\n` +
        `    lsof -ti tcp:${PORT}          # what is holding it\n` +
        `    kill $(lsof -ti tcp:${PORT})  # stop it\n` +
        `    PORT=9091 npm run mock       # or just use another port\n`,
    );
    process.exit(1);
  }
  throw err;
});

server.listen(PORT, () => {
  console.log(`
  OpenCost mock inference API

    listening   http://localhost:${PORT}
    endpoints   /model/inferenceCost/total
                /model/inferenceCost/timeseries
    scenario    ${scenario} — ${SCENARIOS[scenario]}

    switch      http://localhost:${PORT}/mock/scenario/degraded
                http://localhost:${PORT}/mock/scenario/healthy
                http://localhost:${PORT}/mock/scenario/empty
                http://localhost:${PORT}/mock/scenario/error500
                http://localhost:${PORT}/mock/scenario/slow

  Fixtures are shared with the Vitest suite, so what you see here is what the
  tests assert against.
`);
});
