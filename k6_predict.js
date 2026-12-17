// k6 latency test for the CTR service.
//   python loadtest/make_k6_payloads.py           # writes loadtest/payloads.json from the test day
//   k6 run -e BASE_URL=http://localhost:8000 loadtest/k6_predict.js
// Fails the run if p99 >= 10 ms or the error rate >= 0.1%.
import http from "k6/http";
import { check } from "k6";
import { SharedArray } from "k6/data";

const payloads = new SharedArray("payloads", () => JSON.parse(open("./payloads.json")));
const BASE = __ENV.BASE_URL || "http://localhost:8000";

export const options = {
  scenarios: {
    steady: { executor: "constant-arrival-rate", rate: 500, timeUnit: "1s", duration: "60s",
              preAllocatedVUs: 50, maxVUs: 200 },
  },
  thresholds: {
    http_req_duration: ["p(99)<10"],
    http_req_failed: ["rate<0.001"],
  },
};

export default function () {
  const body = payloads[Math.floor(Math.random() * payloads.length)];
  const res = http.post(`${BASE}/predict`, JSON.stringify(body), {
    headers: { "Content-Type": "application/json" },
  });
  check(res, {
    "status 200": (r) => r.status === 200,
    "ctr in [0,1]": (r) => { const c = r.json("ctr"); return c >= 0 && c <= 1; },
  });
}
