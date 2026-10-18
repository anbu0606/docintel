# Observability, Monitoring & Alerting Standard (OBS-STD-310)

## 1. Telemetry Collection
### 1.1 Metrics Collection & Retention
- Every production service must expose Prometheus-compatible metrics on the `/metrics` endpoint, scraped every 15 seconds.
- The four golden signals (latency, traffic, errors, saturation) are mandatory for every customer-facing service.
- Raw metrics are retained at full resolution for 15 days, then downsampled to 5-minute resolution and kept for 13 months.
- Metric names must follow the pattern `<team>_<service>_<measurement>_<unit>`, for example `payments_api_request_duration_seconds`.

### 1.2 Structured Logging Requirements
- Application logs must be emitted as single-line JSON with the fields `timestamp`, `level`, `service`, `correlation_id` and `message`.
- Permitted log levels are `DEBUG`, `INFO`, `WARN`, `ERROR` and `FATAL`. `DEBUG` logging is disabled in production by default and may be enabled for at most 4 hours during an active investigation.
- Logs must never contain secrets, full payment card numbers or raw authentication tokens. Detected secrets are redacted by the log pipeline and raise alert `OBS-SEC-207`.

### 1.3 Distributed Tracing
- All services propagate W3C Trace Context headers and export spans through OpenTelemetry.
- The default head-based trace sampling rate is 10% of requests. Requests that return an HTTP 5xx error are always sampled at 100%.
- Trace data is retained for 7 days.

## 2. Alerting Policy
### 2.1 Alert Thresholds
- A warning alert fires when a service's HTTP 5xx error rate exceeds 1% over a 5-minute window.
- A critical alert fires when the HTTP 5xx error rate exceeds 5% over a 5-minute window, or when the service fails its health check for 3 consecutive minutes.
- CPU saturation above 85% for 10 minutes raises a capacity warning.
- Error Code `OBS-ALRT-112`: Emitted when an alert rule fails to evaluate because its underlying metric has stopped reporting (a "dead man's switch" condition).

### 2.2 SLO Burn-Rate Alerts
- Every customer-facing service defines a Service Level Objective (SLO) and an error budget.
- A fast-burn alert pages the on-call engineer when 2% of the monthly error budget is consumed within 1 hour (a burn rate of 14.4).
- A slow-burn alert opens a ticket when 10% of the monthly error budget is consumed within 3 days.

## 3. On-Call & Escalation
### 3.1 On-Call Rotation
- Each service team runs a weekly on-call rotation with one primary and one secondary engineer. Rotations hand over every Monday at 10:00 AM AEST.
- The primary on-call must acknowledge a page within 5 minutes. If the page is not acknowledged within 5 minutes it escalates to the secondary, and after a further 10 minutes to the engineering manager.
- On-call engineers receive a time-in-lieu allowance of 4 hours for every overnight page that requires more than 30 minutes of work.

### 3.2 Dashboards & Runbooks
- Every alert must link to a runbook that describes the symptom, likely causes, diagnostic queries and mitigation steps.
- Alerts without a linked runbook are rejected by the alerting configuration linter with error code `OBS-LINT-031`.
