# Engineering Runbook: Deployment Process

> **Fictional company notice:** This document describes internal
> engineering process for **Meridian Softworks**, a fictional B2B SaaS
> company created for this portfolio demo. No real company or system is
> represented.

## Overview

Meridian Softworks' flagship product, **Meridian Flow**, is deployed to
production multiple times per day using a trunk-based development model
with automated CI/CD. This document describes the standard deployment
process for backend services.

## Branching and Merge Strategy

All work happens on short-lived feature branches off `main`. Branches must
be merged via pull request with at least **one approving review** and a
passing CI pipeline. Direct pushes to `main` are disabled at the repository
level.

## CI/CD Pipeline Stages

1. **Lint & unit tests** — runs on every push, must complete in under 8
   minutes.
2. **Integration tests** — runs against a containerized staging database,
   must pass before merge.
3. **Build & containerize** — produces a versioned Docker image tagged with
   the short commit SHA.
4. **Deploy to staging** — automatic on merge to `main`.
5. **Deploy to production** — requires a manual "Promote" click in the
   deployment dashboard by an engineer with **Deployer** role, after
   smoke-testing staging.

## Deployment Windows

Production deployments are permitted **Monday through Thursday, 9am–4pm**
in the team's local timezone. Deployments are **not permitted on Fridays**,
weekends, or during the last 3 business days of each fiscal quarter, except
for emergency hotfixes approved by an Engineering Manager.

## Rollback Procedure

If a deployment causes elevated error rates (as flagged by the
`prod-error-rate` alert) or a failed health check, the on-call engineer
should:

1. Click "Rollback" in the deployment dashboard to redeploy the previous
   known-good image — this typically completes in under **2 minutes**.
2. Post an incident summary in the `#incidents` Slack channel.
3. File a post-incident review ticket within 24 hours if the rollback was
   triggered by a customer-facing error.

## Feature Flags

New functionality should ship behind a feature flag using the internal
`FlowFlags` service so it can be disabled without a full rollback. Flags
older than **90 days** should be cleaned up or promoted to permanent code
during the next sprint's tech-debt slot.

## Database Migrations

Schema migrations must be backward-compatible with the previous release
(the "expand/contract" pattern) so that rollback of application code never
requires a corresponding database rollback. Migrations run automatically
as a pre-deploy step and are logged in the `#db-migrations` channel.

Questions about deployment should go to `#eng-platform` on Slack.
