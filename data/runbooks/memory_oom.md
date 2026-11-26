# Out of memory (OOMKilled) pods
Symptoms: heap climbing over days, pods OOMKilled and restarting, latency rising.
Fix: increase memory or replicas to stop the restarts, then profile the leak. A deploy from several days ago is not a rollback candidate under the rollback policy; open a bug against it.
