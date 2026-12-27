#!/usr/bin/env node
/**
 * Agent-Serving-Bench External SLA Probe -> Healthchecks.io
 * Verifies live Worker endpoints (/, /llms.txt) and reports pass (/) or fail (/fail).
 *
 * Usage:
 *   HC_PING_URL="https://hc-ping.com/<uuid>" node scripts/healthcheck-ping.mjs
 */

const BASE_URL = process.env.BENCH_URL || "https://an-maya-agent-serving-bench.moonlightlabs.workers.dev";
const HC_PING_URL = process.env.HC_PING_URL || "";

async function checkEndpoint(path) {
  const res = await fetch(`${BASE_URL}${path}`, { signal: AbortSignal.timeout(10000) });
  if (!res.ok) throw new Error(`${path} returned HTTP ${res.status}`);
  const text = await res.text();
  if (!text || text.trim().length < 20) throw new Error(`${path} returned empty body`);
  return { path, status: res.status, bytes: text.length };
}

async function run() {
  try {
    const checks = [await checkEndpoint("/"), await checkEndpoint("/llms.txt")];
    console.log(JSON.stringify({ ok: true, target: BASE_URL, checks }));
    if (HC_PING_URL) {
      const pingRes = await fetch(HC_PING_URL, {
        method: "POST",
        body: JSON.stringify({ ok: true, target: BASE_URL, checks }),
        signal: AbortSignal.timeout(8000),
      });
      if (!pingRes.ok) throw new Error(`Healthchecks ping failed: HTTP ${pingRes.status}`);
      console.log("Healthchecks.io ping: OK");
    }
  } catch (err) {
    console.error(JSON.stringify({ ok: false, target: BASE_URL, error: err.message }));
    if (HC_PING_URL) {
      try {
        await fetch(`${HC_PING_URL.replace(/\/$/, "")}/fail`, {
          method: "POST",
          body: err.message,
          signal: AbortSignal.timeout(8000),
        });
      } catch (_) {}
    }
    process.exit(1);
  }
}

run();
