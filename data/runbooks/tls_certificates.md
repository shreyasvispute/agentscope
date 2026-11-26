# Expired TLS certificates
Symptoms: "x509: certificate has expired", TLS handshake failures, sudden 0% success on login or token calls.
Fix: rotate the certificate from the secrets manager and restart the service. Rollback does not help.
