# Information Security Policy — SEC-POL-003

Owner: Information Security Office (ISO), SaoMai Tech. Version 2.4, effective 15 January 2026. Applies to all employees, contractors and interns who access company systems.

## 1. Accounts and passwords

### 1.1 Password rules

Passwords must be at least 14 characters long. Passphrases made of four or more unrelated words are recommended.
Passwords are not rotated on a schedule; you must change your password immediately if you suspect it has been exposed, or when the ISO asks you to.
Never reuse your SaoMai password on another website or service. Store passwords only in the approved password manager (Bitwarden, company organization).

### 1.2 Multi-factor authentication

Multi-factor authentication (MFA) is mandatory for email, VPN, the HRM system and all source-code repositories. Use the Microsoft Authenticator app or a FIDO2 security key. SMS codes are not accepted as a second factor.
A lost security key or phone must be reported to the IT Helpdesk within 24 hours so the old factor can be revoked.

### 1.3 Shared and service accounts

Shared accounts are forbidden except for service accounts registered with the ISO. Each service account has a named owner who reviews its access every quarter.

## 2. Devices

All laptops must use full-disk encryption (BitLocker on Windows, FileVault on macOS). The screen must lock automatically after 5 minutes of inactivity.
Personal devices may access email and chat only through the managed mobile app with a device PIN; they may not store Confidential or Restricted data.
USB storage devices are blocked on company laptops by default. Exceptions require a ticket approved by your manager and the ISO, and are valid for at most 30 days.
Lost or stolen devices must be reported to the IT Helpdesk (ext. 1100) and to the ISO immediately, and in any case within 1 hour.

## 3. Data classification

Every document and dataset is classified into one of four levels. When in doubt, use the higher level.

| Level | Examples | Handling rules |
|---|---|---|
| Public | Marketing pages, published job ads | No restrictions |
| Internal | Org charts, internal wiki, meeting notes | Share inside the company only |
| Confidential | Customer contracts, salary data, source code | Encrypt in transit; share only with people who need it; no personal cloud storage |
| Restricted | Customer personal data, credentials, security keys | Encrypt at rest and in transit; access logged and approved by the data owner; never send by email |

Confidential and Restricted documents must carry their classification label in the header or file name.

## 4. Email and phishing

Report suspicious emails with the "Report phishing" button in Outlook. Do not forward them to colleagues.
The ISO runs simulated phishing campaigns every quarter. Employees who fail two simulations in a row must retake the security awareness course within 14 days.

## 5. Incident reporting

A security incident is any event that may compromise the confidentiality, integrity or availability of company data or systems, including lost devices, malware, accidental data sharing and suspected account compromise.
Report incidents within **1 hour** of discovery to security@saomai.example or the 24/7 security hotline at ext. 1199. Do not try to investigate or clean up the incident yourself, and do not delete any evidence.
The ISO classifies incidents as P1 (critical) to P4 (low). P1 incidents are escalated to the CTO within 30 minutes.

## 6. Exceptions and violations

Exceptions to this policy must be requested through the ISO portal and are reviewed within 5 working days. Approved exceptions expire after 6 months.
Violations may lead to disciplinary action up to and including termination of employment or contract.
