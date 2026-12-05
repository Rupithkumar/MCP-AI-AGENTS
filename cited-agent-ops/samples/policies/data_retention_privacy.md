DOC_ID: POL-PRIV-04
# Data Retention, GDPR & Audit Logging Policy

## Audit Trail Retention
All automated agent workflow checkpoints, tool invocations, critic verification decisions, and human approval signatures are recorded in an immutable audit log retained for 7 years to support SOC 2 and financial compliance audits.

## GDPR & Customer Deletion Requests
Under GDPR, European and UK customers may request export or erasure of personal support ticket data within 30 calendar days. Financial invoice records subject to statutory tax law are retained in anonymized archival storage.

## Context Window & Tool Output Hygiene
Oversized raw document payloads retrieved by automated tools must be pruned to the configured context budget before prompt assembly to minimize unnecessary PII exposure and prevent token cost spikes.
