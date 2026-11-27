# Expired secrets and API keys
Symptoms: every call to one provider fails with 401/403 starting at one exact moment, often at midnight UTC, and the key's notAfter date is in the log. Nothing was deployed.
Fix: rotate the key in the secret store, then restart the service so it reloads the secret. A rollback does not help because the key is expired in every version.
Calendar the expiry date of every provider key; alert 14 days ahead.
