# Backup, Restore & Disaster Recovery Policy (DR-POL-220)

## 1. Recovery Objectives
### 1.1 Recovery Tiers (RPO and RTO)
- Tier-1 systems (payments, authentication, customer ledger): Recovery Point Objective (RPO) of 5 minutes and Recovery Time Objective (RTO) of 1 hour.
- Tier-2 systems (internal APIs, reporting databases): RPO of 1 hour and RTO of 4 hours.
- Tier-3 systems (analytics sandboxes, development tooling): RPO of 24 hours and RTO of 72 hours.
- The data owner assigns each system's tier during the architecture review, and the tier is recorded in the service catalogue.

## 2. Backup Standards
### 2.1 Backup Schedule & Retention
- Tier-1 databases use continuous point-in-time recovery with transaction logs shipped every 5 minutes, plus a full snapshot every 24 hours.
- Tier-2 databases take an automated full snapshot every 24 hours and incremental backups every hour.
- Daily snapshots are retained for 35 days. Monthly snapshots are retained for 12 months.
- Backups of financial records follow the 7-year retention rule defined in the Enterprise Cloud Security Standard and are stored in an immutable vault.

### 2.2 Backup Encryption & Isolation
- All backups are encrypted with a Customer-Managed Key (CMK) that is separate from the key used for the primary database.
- Backup copies are replicated to a second region (Sydney primary, Melbourne secondary) and to a dedicated backup account that production engineers cannot write to.
- Deleting a backup vault requires approval from two members of the security team.

## 3. Restore & Disaster Recovery Operations
### 3.1 Restore Testing
- A random sample of Tier-1 and Tier-2 backups is restored into an isolated environment every month to prove recoverability.
- A restore test fails if the restored data is older than the system's RPO or if the restore takes longer than the system's RTO.
- Error Code `BKP-RST-517`: Emitted when a restore job cannot decrypt a backup because the backup CMK is disabled or the restore role lacks `kms:Decrypt` permission.

### 3.2 Disaster Recovery Drills & Failover
- A full regional failover drill is performed twice a year, in March and September.
- Regional failover is declared by the incident commander and must not be triggered automatically.
- DNS failover to the secondary region uses a record TTL of 60 seconds so clients switch within roughly one minute.
- After a real failover, a blameless post-incident review is required within 5 business days.
