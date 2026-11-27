# Disk full and capacity limits
Symptoms: "no space left on device", writes failing with 500, disk usage climbing over days, or CPU at 100% with a worker queue full and request rate far above normal.
Fix for disk: free space (delete old logs and temp files), restore the log retention job, then add capacity.
Fix for CPU or traffic saturation: scale out replicas first, then find the cause of the extra load (campaign, retry storm).
Rolling back does not help unless a deploy changed resource use. Category: resource_exhaustion.
