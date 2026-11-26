# Kafka consumer lag
Symptoms: consumer group lag growing, stale data downstream (e.g. stock counts), a partition stuck on one offset.
Common cause: a poison message the consumer cannot process.
Fix: skip or dead-letter the poison message and restart the consumer. Check whether lag started before any recent deploy before blaming the deploy.
