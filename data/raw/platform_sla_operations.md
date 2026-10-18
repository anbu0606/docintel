# Platform Reliability, Incident Response & SLA Playbook (OPS-SOP-501)

## 1. Service Level Agreements (SLAs) & Performance Targets
### 1.1 Uptime Commitments & Maintenance Windows
- The platform guarantees a monthly uptime commitment of 99.95% availability for all customer-facing API endpoints.
- Planned maintenance must be scheduled during the designated maintenance window on Sundays between 02:00 AM and 04:00 AM AEST.
- Customers must receive at least 72 hours written notice prior to any scheduled maintenance that could impact availability.

### 1.2 Latency Thresholds (P50, P95, P99)
- Read Endpoints (GET queries): P50 latency must remain below 80 milliseconds. P95 latency must remain below 200 milliseconds. P99 latency must not exceed 500 milliseconds under standard load.
- Mutation Endpoints (POST/PUT ingestion): P50 latency must remain below 250 milliseconds. P95 latency must remain below 500 milliseconds.
- Any microservice exceeding P95 latency of 750 milliseconds for 3 consecutive 5-minute sampling intervals will trigger an automated scaling event.

## 2. Incident Management & Severity Tiers
### 2.1 Severity Classification Matrix
- **Severity 1 (P1 - Critical Outage):** Complete service unavailability or critical data corruption affecting more than 10% of active tenant traffic. Maximum initial response time is 15 minutes. Automated PagerDuty escalation triggers the incident commander and an executive bridge.
- **Severity 2 (P2 - Major Degradation):** Core business feature inoperable with no immediate operational workaround, affecting between 1% and 10% of tenants. Maximum response time is 30 minutes.
- **Severity 3 (P3 - Minor Disruption):** Non-critical feature failure with an existing functional workaround, or performance degradation within acceptable bounds. Maximum response time is 4 business hours.
- **Severity 4 (P4 - Informational / Cosmetic):** Documentation errors, minor UI inconsistencies, or feature enhancement requests. Handled within regular sprint cycles.

### 2.2 Post-Incident Review (PIR) Timeline
- A blameless Post-Incident Review (PIR) is mandatory for all P1 and P2 incidents.
- The preliminary incident timeline must be distributed within 24 hours of incident resolution.
- The completed PIR document containing root cause analysis (RCA), contributing factors, and preventative action items must be signed off within 5 business days.

## 3. Resilience Engineering: Circuit Breakers & Traffic Shaping
### 3.1 Downstream Circuit Breaker Configuration
- All HTTP clients calling downstream services or external LLM providers must wrap requests in an active circuit breaker.
- The failure threshold is configured via parameter `CB_FAIL_THRESHOLD=5` consecutive 5xx errors or network timeouts within a 10-second rolling window.
- When tripped to the Open state, all requests fail fast immediately, returning fallback cached data or an HTTP 503 error without hitting the downstream service.
- The circuit breaker remains Open for a cooldown period of 30 seconds before transitioning to the Half-Open state.
- In the Half-Open state, 10% of incoming probe requests are sent to the downstream dependency. If 3 consecutive probes succeed, the circuit resets to Closed.

### 3.2 Ingress Rate Limiting & Quotas
- API ingress enforces rate limiting using a distributed Redis token bucket algorithm.
- Standard Tier API keys are capped at 100 requests per minute (RPM) with a burst capacity of 20 tokens.
- Enterprise Tier API keys are allocated 1,000 requests per minute (RPM) with a burst capacity of 100 tokens.
- When an account exceeds its quota, the gateway immediately returns `HTTP 429 Too Many Requests` with a `Retry-After: <seconds>` response header.
- Throttling metrics are tracked under metric identifier `METRIC-RL-429-THROTTLE`.

## 4. Canary Deployments & Automated Rollback Criteria
- New service versions are deployed using a canary rollout pattern: 5% of production traffic for 15 minutes, stepping to 25% for 30 minutes, before 100% cutover.
- Automated rollback is immediately executed by the deployment controller if:
  1. The canary HTTP 5xx error rate exceeds 0.5% over a 5-minute rolling window.
  2. The canary P95 latency increases by more than 25% compared to the baseline stable version.
- Automated rollback completes within 60 seconds with zero operator intervention required.
