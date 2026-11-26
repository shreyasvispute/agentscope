# Rollback policy
Roll back a service ONLY when all three are true:
1. The service itself (not a dependency) is the root cause.
2. A deploy of that service happened within 2 hours before the incident started.
3. The errors started after that deploy, and the deploy's change plausibly explains them.
Never roll back to fix a problem that started before the deploy, or that comes from an external provider.
Rollbacks need approval from the on-call engineer. Roll back to the deploy's "previous" version.
