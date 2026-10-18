# Developer Microservices & Ingestion API Specification (API-SPEC-204)

## 1. Request Protocol & Header Governance
### 1.1 Mandatory Headers for All Requests
Every HTTP request dispatched to the internal API Gateway must provide the following standard headers:
- `Authorization`: `Bearer <jwt_token>` containing a valid RSA-signed authentication token.
- `X-Correlation-Id`: A RFC 4122 compliant UUID v4 used by OpenTelemetry to trace requests across microservice boundaries.
- `Content-Type`: Must be `application/json; charset=utf-8`.
- If `X-Correlation-Id` is missing from an incoming request, the gateway generates a fresh UUID and attaches it before routing downstream.

### 1.2 Idempotency Key Semantics
- All mutation endpoints (`POST`, `PUT`, `PATCH`) must supply an `X-Idempotency-Key` header with a client-generated unique string (e.g., UUID or hash of business payload).
- Idempotency records are cached in Redis with a Time-To-Live (TTL) of 24 hours (86,400 seconds).
- If a client retries a mutation with an identical idempotency key that has already completed successfully, the gateway returns the stored response immediately with HTTP status `200 OK` and includes the response header `X-Cache-Lookup: IDEMPOTENT-HIT`.
- Error Code `ERR-INGEST-704`: Emitted if a duplicate idempotency key is submitted while the initial transaction is still actively processing in a worker thread.

## 2. Pagination & Data Streaming Standards
### 2.1 Cursor-Based Keyset Pagination
- All list and query endpoints returning collections must use cursor-based pagination. Offset-based (`LIMIT/OFFSET`) pagination is prohibited due to performance degradation at depth.
- Default page size is `limit=20` items. Maximum permissible page size is `limit=100` items.
- The response envelope must include:
  ```json
  {
    "items": [...],
    "pagination": {
      "has_more": true,
      "next_cursor": "eyJpZCI6IDE4NDk5MiwgInRzIjogMTcxOTIwMH0="
    }
  }
  ```
- To fetch the subsequent page, the client must pass the exact opaque string in the query parameter `?cursor=<next_cursor>`.

## 3. Error Handling Contract (RFC 7807)
- All error responses strictly conform to RFC 7807 Problem Details.
- The standard error payload schema is:
  ```json
  {
    "type": "https://api.internal/errors/validation-failure",
    "title": "Invalid Request Payload",
    "status": 422,
    "detail": "The field 'retention_days' must be an integer between 30 and 2555.",
    "error_code": "ERR-INGEST-701",
    "correlation_id": "c8d62b6a-8b83-4908-9df2-04e3b7bca061",
    "timestamp": "2026-09-06T12:00:00Z"
  }
  ```
- Error Code `ERR-INGEST-701`: Schema validation error where one or more payload fields fail type checks or business constraints.

## 4. Client Resiliency & Exponential Backoff
- When encountering HTTP `429 Too Many Requests` or transient `503 Service Unavailable` responses, client SDKs must implement truncated exponential backoff with full jitter.
- The mathematical backoff formula is:
  `wait_seconds = min(max_backoff, base_interval * (2 ** retry_attempt)) * random_jitter(0.5, 1.5)`
- Configuration recommendations:
  - `base_interval`: 0.1 seconds (100 ms)
  - `max_backoff`: 10.0 seconds
  - `max_retries`: 4 attempts before escalating to an unrecoverable failure.
