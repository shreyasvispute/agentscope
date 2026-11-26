# Database connection pool exhaustion
Symptoms: "Connection is not available", pool wait time rising, active == max connections, 503s.
Common cause: a config change lowered the pool size, or a slow query holds connections.
Fix: if a recent deploy changed pool settings, roll back that deploy. Otherwise raise the pool size and find slow queries.
