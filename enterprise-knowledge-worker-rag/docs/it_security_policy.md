# IT Policy: Security and Acceptable Use

> **Fictional company notice:** This document describes internal IT policy
> for **Meridian Softworks**, a fictional B2B SaaS company created for this
> portfolio demo. No real company or system is represented.

## Overview

This policy governs the acceptable use of Meridian Softworks' computing
resources, accounts, and data by employees and contractors.

## Password and Authentication

- Multi-factor authentication (MFA) is **required** on all company systems,
  including email, GitHub, and the HR portal.
- Passwords must be at least **14 characters**, managed through the company
  password manager (1Password Business). Password reuse across personal
  and work accounts is prohibited.
- Shared credentials for service accounts must be stored in the
  `service-accounts` 1Password vault, never in code or chat.

## Device Security

- All company laptops must have full-disk encryption enabled and
  auto-lock after **5 minutes** of inactivity.
- Software installed on company devices must come from the approved
  catalog in the IT self-service portal; installing unapproved software
  requires IT security review.
- Lost or stolen devices must be reported to `it-security@meridiansoftworks.example`
  within **1 hour** of discovery so the device can be remotely wiped.

## Data Classification

- **Public** — approved for external release (marketing material, public docs).
- **Internal** — for employee use only (this document, internal wikis).
- **Confidential** — customer data, financial data, source code. Requires
  need-to-know access and must never be shared outside approved systems.
- **Restricted** — PII, security credentials, and legal matters. Access is
  logged and reviewed quarterly.

## Access Requests

Access to systems beyond your default role-based access is requested
through the IT self-service portal and requires manager approval.
Access reviews are conducted **quarterly**; unused access is automatically
revoked after **90 days** of inactivity.

## Incident Reporting

Suspected security incidents (phishing, suspicious account activity,
potential data exposure) must be reported immediately to
`it-security@meridiansoftworks.example` or the `#security-incidents`
Slack channel. Do not attempt to investigate or remediate the issue
yourself — the Security team will triage.

## Acceptable Use

Company systems are provided for business use. Limited, reasonable personal
use (e.g., checking personal email) is permitted as long as it does not
interfere with work duties or violate law or company policy. Use of company
systems to access illegal content, run cryptocurrency mining, or exfiltrate
company data for personal gain is grounds for immediate termination.

## Third-Party AI Tools

Employees may use approved AI coding and writing assistants listed in the
IT self-service catalog. Confidential or Restricted data must **never** be
pasted into a third-party AI tool that has not been reviewed and approved
by the Security team.
