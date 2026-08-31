# Engineering Runbook: On-Call Guide

> **Fictional company notice:** This document describes internal
> engineering process for **Meridian Softworks**, a fictional B2B SaaS
> company created for this portfolio demo. No real company or system is
> represented.

## Overview

Every backend engineer at Meridian Softworks rotates through the on-call
schedule for the **Meridian Flow** platform. This guide covers rotation
structure, escalation, and response expectations.

## Rotation Structure

On-call is a **primary + secondary** model with weekly rotations, managed
in PagerDuty. Rotations start every Monday at **9:00am** in the engineer's
local timezone. The primary on-call is the first responder for all pages;
the secondary is paged automatically if the primary does not acknowledge
within **10 minutes**.

## Severity Levels

- **SEV1** — Full outage or data loss affecting all customers. Page
  immediately, acknowledge within 5 minutes, and start an incident channel.
- **SEV2** — Major functionality degraded for a subset of customers.
  Acknowledge within 15 minutes.
- **SEV3** — Minor issue, no immediate customer impact. Can be triaged
  during business hours.

## Response Expectations

- **Acknowledge** the page within the SLA for its severity.
- **Assess** impact and post an initial status update in `#incidents`
  within 15 minutes of acknowledgment for SEV1/SEV2 issues.
- **Mitigate** first, root-cause later — the immediate goal is restoring
  service (e.g., rollback, feature-flag kill switch, scaling up), not
  necessarily fixing the underlying bug during the incident.
- **Communicate** status updates every 30 minutes for SEV1 incidents until
  resolved.

## Common Runbook Scenarios

### High API Latency
1. Check the `api-gateway` dashboard for CPU/memory saturation.
2. Check for a recent deploy correlated with the latency spike; roll back
   if found.
3. Scale the affected service horizontally via the autoscaling console if
   saturation is the cause.

### Database Connection Pool Exhaustion
1. Check the `db-connections` Grafana panel.
2. Identify the top query consumer via `pg_stat_activity`.
3. Consider temporarily raising the connection pool limit as a stopgap
   while the root cause is investigated.

### Failed Background Jobs
1. Check the `job-queue-depth` alert and the dead-letter queue.
2. Requeue failed jobs only after confirming the underlying cause (e.g., a
   downstream dependency) has been resolved.

## Handoff

At the end of each rotation, the outgoing primary posts a handoff summary
in `#oncall-handoff` covering any open incidents, recent alerts, and
anything the incoming primary should watch for.

## Compensation

On-call engineers receive a stipend of **$150 per week** of primary
rotation and **$75 per week** of secondary rotation, paid on the following
payroll cycle.
