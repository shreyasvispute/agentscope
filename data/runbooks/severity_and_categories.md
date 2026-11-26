# Incident categories
- deploy_regression: a recent deploy of the service broke it. Fix: rollback (see rollback policy).
- dependency_outage: the service fails because something it calls (internal or external provider) is failing. The root cause service is the failing dependency, not the service that raised the alert.
- config_expiry: an expired certificate, secret or credential. Fix: rotate it.
- resource_exhaustion: memory, CPU, disk or connection limits reached (e.g. OOMKilled, leak). Fix: restart, scale, then find the leak.
- data_pipeline_lag: a queue or stream consumer is behind (consumer lag). Fix: unblock the consumer.
- no_issue: a short spike that already recovered, or a known scheduled job. No action beyond noting it.
