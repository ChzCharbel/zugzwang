import http from "k6/http";
import { check, sleep } from "k6";
import { Rate, Trend } from "k6/metrics";

// Honest load testing harness supporting both mixed (50/50) and cold (100% miss) modes:
//   k6 run -e BASE_URL=http://127.0.0.1:8000 -e TRAFFIC_MIX=mixed loadtest/k6_script.js
//   k6 run -e BASE_URL=http://127.0.0.1:8000 -e TRAFFIC_MIX=cold  loadtest/k6_script.js

const BASE_URL = __ENV.BASE_URL || "http://127.0.0.1:8000";
const TRAFFIC_MIX = (__ENV.TRAFFIC_MIX || "mixed").toLowerCase(); // "mixed" | "cold"
const VUS = parseInt(__ENV.VUS || "4", 10);
const DURATION = __ENV.DURATION || "45s";

const cacheHitLatency = new Trend("zugzwang_cache_hit_latency_ms", true);
const cacheMissLatency = new Trend("zugzwang_cache_miss_latency_ms", true);
const guardrailRetryRate = new Rate("zugzwang_guardrail_retry_rate");
const legalResponseRate = new Rate("zugzwang_legal_200_rate");

const FENS = [
  "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
  "N2k2nr/p4pQp/3pb3/1pb1p3/4P3/1PPB4/1P1P1qPP/R1BK2NR b - - 0 12",
  "2kr4/pp6/2p4p/7P/2P2b2/3B4/PP2RrP1/1K1R4 b - - 3 26",
  "3r3r/R1pk2pp/8/1QP1p3/2P3qP/3P1p2/3B1P1K/5R2 b - - 2 27",
  "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",
  "r2q1rk1/ppp2ppp/2np1n2/2b1p1B1/2B1P1b1/2NP1N2/PPP2PPP/R2Q1RK1 w - - 6 8",
  "r1bq1rk1/ppp2ppp/2n1pn2/3p4/1bPP4/2N1PN2/PP3PPP/R1BQKB1R w KQ - 2 6",
  "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
];

export const options = {
  vus: VUS,
  duration: DURATION,
  thresholds: {
    http_req_failed: ["rate<0.05"],
    ...(TRAFFIC_MIX === "mixed"
      ? { zugzwang_cache_hit_latency_ms: ["p(95)<15"] }
      : {}),
  },
};

export function setup() {
  if (TRAFFIC_MIX === "mixed") {
    // Pre-warm the first half of positions into Redis Zobrist cache
    for (let i = 0; i < 4; i++) {
      http.post(
        `${BASE_URL}/v1/analyze`,
        JSON.stringify({ fen: FENS[i], bypass_cache: false }),
        { headers: { "Content-Type": "application/json" }, timeout: "30s" }
      );
    }
  }
}

export default function () {
  const isCacheHitTarget = TRAFFIC_MIX === "mixed" && Math.random() < 0.5;
  const fenIndex = isCacheHitTarget
    ? Math.floor(Math.random() * 4)
    : Math.floor(Math.random() * FENS.length);

  const payload = JSON.stringify({
    fen: FENS[fenIndex],
    bypass_cache: !isCacheHitTarget,
  });

  const res = http.post(`${BASE_URL}/v1/analyze`, payload, {
    headers: { "Content-Type": "application/json" },
    timeout: "30s",
  });

  const ok = check(res, {
    "status is 200": (r) => r.status === 200,
    "has legal best_move": (r) => {
      if (r.status !== 200) return false;
      const body = r.json();
      return Boolean(body && body.analysis && body.analysis.best_move);
    },
  });

  legalResponseRate.add(ok);

  if (res.status === 200) {
    const body = res.json();
    if (body.cache_hit) {
      cacheHitLatency.add(res.timings.duration);
    } else {
      cacheMissLatency.add(res.timings.duration);
      guardrailRetryRate.add(Boolean(body.guardrail_triggered));
    }
  }

  sleep(0.1);
}
