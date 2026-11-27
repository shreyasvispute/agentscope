# Rolling deploys and short error blips
During a rolling update, pods restart in batches and a brief 5xx burst is normal. If the rollout completed and the error rate is back to baseline, the incident is over: category no_issue, no rollback.
Only treat a deploy as the cause if errors persist after the rollout completes.
