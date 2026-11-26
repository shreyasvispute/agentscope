# Payment provider (PayGate) degradation
Symptoms: timeouts on /v1/authorize, circuit breaker open, PayGate status page shows degraded.
Services that call payments (orders, checkout) will show timeouts too; the root cause is still payments/PayGate.
Fix: do not roll back. Fail over to the backup provider route, tell support, and watch the PayGate status page.
