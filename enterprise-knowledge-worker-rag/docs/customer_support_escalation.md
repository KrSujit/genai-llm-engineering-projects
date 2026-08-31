# Customer Support: Escalation Guide

> **Fictional company notice:** This document describes internal support
> process for **Meridian Softworks**, a fictional B2B SaaS company created
> for this portfolio demo. No real company, customer, or system is
> represented.

## Overview

This guide defines how Customer Support handles and escalates tickets for
**Meridian Flow**, including response-time targets by plan tier.

## Support Tiers by Plan

- **Starter:** Community forum and email support, best-effort response,
  typically within **3 business days**.
- **Team:** Email and chat support, target first response within
  **1 business day**.
- **Enterprise:** Dedicated Slack Connect channel and phone support,
  target first response within **4 business hours**, 24/5 coverage.

## Ticket Severity Definitions

- **P1 (Critical):** Customer's production workflows are completely down.
  Target first response: **1 hour** (Enterprise), **4 hours** (Team).
- **P2 (High):** Major feature broken, workaround exists. Target first
  response: **4 hours** (Enterprise), **1 business day** (Team).
- **P3 (Normal):** Minor bug, question, or feature request. Target first
  response: **1 business day** (Enterprise), **3 business days** (Team).

## Escalation Path

1. **Support Agent** triages and attempts resolution using the internal
   knowledge base and known-issues list.
2. If unresolved within the severity SLA, the agent escalates to the
   **Support Team Lead**, tagging the relevant product area.
3. P1 issues that involve a suspected platform-wide outage are escalated
   immediately to the on-call Engineering team via the `#incidents`
   Slack channel (see the Engineering On-Call Runbook).
4. Enterprise customers with an assigned Customer Success Manager (CSM)
   are looped in on any P1/P2 ticket automatically.

## Refunds and Credits

Support agents may issue service credits up to **$100** without further
approval for verified service issues. Credits above $100, or any cash
refund, require Support Team Lead approval. SLA-breach credits for
Enterprise customers follow the uptime SLA formula defined in the Product
FAQ.

## Known-Issue Communication

When a P1/P2 issue affects multiple customers, Support posts a status
update to the public status page within **30 minutes** of confirming
impact, and updates it at least every **60 minutes** until resolved.

## Closing Tickets

Tickets are marked "Resolved" after customer confirmation, or
automatically after **5 days** of no customer response following a
proposed resolution. Resolved tickets can be reopened by the customer
within **14 days** without creating a new ticket.

Internal escalation questions should go to `#support-escalations` on Slack.
