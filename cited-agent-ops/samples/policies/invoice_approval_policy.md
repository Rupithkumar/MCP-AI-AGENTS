DOC_ID: POL-FIN-02
# Vendor Invoice Processing & Approval Policy

## Required Invoice Fields
Every vendor invoice submitted for accounts payable must include an invoice number, vendor legal name, ISO 4217 currency code, at least one itemized line item, subtotal, applicable tax, and grand total.

## Arithmetic Verification & Retry Policy
Automated extraction pipelines must verify that quantity multiplied by unit price matches each line item amount, the sum of line items equals the subtotal, and subtotal plus tax equals the grand total within $0.02 rounding tolerance. Discrepancies that cannot be reconciled within 2 automated retries must be escalated to Accounts Payable specialists.

## Payment Approval Thresholds
Invoices totaling $100.00 or more, or any invoice flagged for immediate wire or remittance release, require explicit human approval before payment scheduling. Read-only invoice validation checks under $100.00 may complete without blocking approval.
