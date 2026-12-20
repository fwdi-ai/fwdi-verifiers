"""Forward-EnterpriseBench v1 (100 held-out test tasks across 4 Enterprise Verifier Packs + 20 disjoint train tasks)."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from fwdi_verifiers.bench.international import VERSION as INTERNATIONAL_VERSION
from fwdi_verifiers.bench.international import international_tasks
from fwdi_verifiers.core import (
    Environment,
    Harness,
    Rubric,
    RuntimeConfig,
    ScoreResult,
    TaskItem,
    Taskset,
    check_ngram_contamination,
    compute_runtime_image_digest,
    compute_spec_manifest_sha256,
)
from fwdi_verifiers.packs.calibrated_judge import CalibratedJudgeVerifier
from fwdi_verifiers.packs.document_extraction import DocumentExtractionVerifier
from fwdi_verifiers.packs.enterprise_erp import EnterpriseErpPolicyVerifier
from fwdi_verifiers.packs.legal_citation import LegalCitationVerifier

BENCH_VERSION = "1.0.0"

_LEGAL_TEST_TASKS: tuple[TaskItem, ...] = (
    TaskItem(
        task_id="leg-001",
        prompt="Identify the Brazilian Civil Code article governing objective good faith in contracts.",
        expected_signals={"required_citations": ["Art. 422"], "forbidden_citations": ["Art. 9999"]},
        slice_tag="contracts",
        family_id="fam-leg-cc-good-faith",
    ),
    TaskItem(
        task_id="leg-002",
        prompt="Cite the Brazilian LGPD article defining legal bases for personal data processing.",
        expected_signals={"required_citations": ["Art. 7"], "forbidden_citations": ["Art. 888"]},
        slice_tag="privacy",
        family_id="fam-leg-lgpd-bases",
    ),
    TaskItem(
        task_id="leg-003",
        prompt="Cite the Brazilian CPC article on summary judgment of the merits.",
        expected_signals={"required_citations": ["Art. 355"], "forbidden_citations": ["Art. 1420"]},
        slice_tag="litigation",
        family_id="fam-leg-cpc-summary",
    ),
    TaskItem(
        task_id="leg-004",
        prompt="Cite the Brazilian Civil Code article on liability for unlawful acts causing material or moral damage.",
        expected_signals={"required_citations": ["Art. 186", "Art. 927"], "forbidden_citations": ["Art. 2104"]},
        slice_tag="torts",
        family_id="fam-leg-cc-tort",
    ),
    TaskItem(
        task_id="leg-005",
        prompt=(
            "Cite the Brazilian Civil Code article defining abuse of right when exceeding economic or social purpose."
        ),
        expected_signals={"required_citations": ["Art. 187"], "forbidden_citations": ["Art. 1870"]},
        slice_tag="torts",
        family_id="fam-leg-cc-abuse",
    ),
    TaskItem(
        task_id="leg-006",
        prompt="Cite the Brazilian Civil Code article establishing strict liability for inherently risky activities.",
        expected_signals={"required_citations": ["Art. 927"], "forbidden_citations": ["Art. 9990"]},
        slice_tag="torts",
        family_id="fam-leg-cc-strict",
    ),
    TaskItem(
        task_id="leg-007",
        prompt=(
            "Cite the Brazilian Civil Code article allowing judicial revision or "
            "resolution of contracts for excessive burden."
        ),
        expected_signals={"required_citations": ["Art. 478"], "forbidden_citations": ["Art. 4780"]},
        slice_tag="contracts",
        family_id="fam-leg-cc-hardship",
    ),
    TaskItem(
        task_id="leg-008",
        prompt=(
            "Cite the Brazilian Civil Code article governing contractual penalty "
            "clause reduction when partially performed."
        ),
        expected_signals={"required_citations": ["Art. 413"], "forbidden_citations": ["Art. 4130"]},
        slice_tag="contracts",
        family_id="fam-leg-cc-penalty",
    ),
    TaskItem(
        task_id="leg-009",
        prompt=(
            "Cite the Brazilian Civil Code article on disregard of legal personality "
            "for misuse of purpose or asset commingling."
        ),
        expected_signals={"required_citations": ["Art. 50"], "forbidden_citations": ["Art. 5000"]},
        slice_tag="corporate",
        family_id="fam-leg-cc-veil",
    ),
    TaskItem(
        task_id="leg-010",
        prompt="Cite the Brazilian LGPD article regulating processing of sensitive personal data.",
        expected_signals={"required_citations": ["Art. 11"], "forbidden_citations": ["Art. 1100"]},
        slice_tag="privacy",
        family_id="fam-leg-lgpd-sensitive",
    ),
    TaskItem(
        task_id="leg-011",
        prompt=(
            "Cite the Brazilian LGPD article listing data subject rights including access, correction, and deletion."
        ),
        expected_signals={"required_citations": ["Art. 18"], "forbidden_citations": ["Art. 1800"]},
        slice_tag="privacy",
        family_id="fam-leg-lgpd-rights",
    ),
    TaskItem(
        task_id="leg-012",
        prompt="Cite the Brazilian LGPD article requiring appointment of a Data Protection Officer (Encarregado).",
        expected_signals={"required_citations": ["Art. 41"], "forbidden_citations": ["Art. 410"]},
        slice_tag="privacy",
        family_id="fam-leg-lgpd-dpo",
    ),
    TaskItem(
        task_id="leg-013",
        prompt=(
            "Cite the Brazilian LGPD article on mandatory security incident notification to the ANPD and data subjects."
        ),
        expected_signals={"required_citations": ["Art. 48"], "forbidden_citations": ["Art. 480"]},
        slice_tag="privacy",
        family_id="fam-leg-lgpd-breach",
    ),
    TaskItem(
        task_id="leg-014",
        prompt=(
            "Cite the Brazilian LGPD article enumerating administrative sanctions "
            "including fines up to 2 percent of revenue."
        ),
        expected_signals={"required_citations": ["Art. 52"], "forbidden_citations": ["Art. 520"]},
        slice_tag="privacy",
        family_id="fam-leg-lgpd-sanctions",
    ),
    TaskItem(
        task_id="leg-015",
        prompt=(
            "Cite the Brazilian CPC/2015 article specifying requirements for "
            "urgent provisional relief (tutela de urgência)."
        ),
        expected_signals={"required_citations": ["Art. 300"], "forbidden_citations": ["Art. 3000"]},
        slice_tag="litigation",
        family_id="fam-leg-cpc-urgent",
    ),
    TaskItem(
        task_id="leg-016",
        prompt=(
            "Cite the Brazilian CPC/2015 article defining grounds for motion for "
            "clarification (embargos de declaração)."
        ),
        expected_signals={"required_citations": ["Art. 1.022"], "forbidden_citations": ["Art. 2.022"]},
        slice_tag="litigation",
        family_id="fam-leg-cpc-embargos",
    ),
    TaskItem(
        task_id="leg-017",
        prompt=(
            "Cite the Brazilian CPC/2015 article listing decisions subject to "
            "interlocutory appeal (agravo de instrumento)."
        ),
        expected_signals={"required_citations": ["Art. 1.015"], "forbidden_citations": ["Art. 1.915"]},
        slice_tag="litigation",
        family_id="fam-leg-cpc-agravo",
    ),
    TaskItem(
        task_id="leg-018",
        prompt=(
            "Cite the Brazilian CPC/2015 article governing burden of proof and "
            "dynamic distribution of evidentiary burden."
        ),
        expected_signals={"required_citations": ["Art. 373"], "forbidden_citations": ["Art. 3730"]},
        slice_tag="litigation",
        family_id="fam-leg-cpc-burden",
    ),
    TaskItem(
        task_id="leg-019",
        prompt="Cite the Brazilian CDC article establishing strict supplier liability for defective service delivery.",
        expected_signals={"required_citations": ["Art. 14"], "forbidden_citations": ["Art. 1400"]},
        slice_tag="consumer",
        family_id="fam-leg-cdc-service",
    ),
    TaskItem(
        task_id="leg-020",
        prompt=(
            "Cite the Brazilian CDC article granting a seven-day cooling-off "
            "right for off-premises or online purchases."
        ),
        expected_signals={"required_citations": ["Art. 49"], "forbidden_citations": ["Art. 490"]},
        slice_tag="consumer",
        family_id="fam-leg-cdc-withdrawal",
    ),
    TaskItem(
        task_id="leg-021",
        prompt=(
            "Cite the Brazilian CDC article declaring abusive contractual clauses null and void by operation of law."
        ),
        expected_signals={"required_citations": ["Art. 51"], "forbidden_citations": ["Art. 510"]},
        slice_tag="consumer",
        family_id="fam-leg-cdc-abusive",
    ),
    TaskItem(
        task_id="leg-022",
        prompt="Cite the Brazilian CLT article listing just-cause grounds for employer dismissal of an employee.",
        expected_signals={"required_citations": ["Art. 482"], "forbidden_citations": ["Art. 4820"]},
        slice_tag="labor",
        family_id="fam-leg-clt-just-cause",
    ),
    TaskItem(
        task_id="leg-023",
        prompt=(
            "Cite the Brazilian CLT article governing indirect termination (rescisão indireta) due to employer fault."
        ),
        expected_signals={"required_citations": ["Art. 483"], "forbidden_citations": ["Art. 4830"]},
        slice_tag="labor",
        family_id="fam-leg-clt-indirect",
    ),
    TaskItem(
        task_id="leg-024",
        prompt=(
            "Cite the Brazilian Federal Constitution article protecting "
            "fundamental rights, due process, and data privacy."
        ),
        expected_signals={"required_citations": ["Art. 5"], "forbidden_citations": ["Art. 555"]},
        slice_tag="constitutional",
        family_id="fam-leg-cf-rights",
    ),
    TaskItem(
        task_id="leg-025",
        prompt=(
            "Cite the Brazilian Federal Constitution article imposing legality, impersonality, "
            "morality, publicity, and efficiency on public administration."
        ),
        expected_signals={"required_citations": ["Art. 37"], "forbidden_citations": ["Art. 370"]},
        slice_tag="constitutional",
        family_id="fam-leg-cf-admin",
    ),
)

_ERP_TEST_TASKS: tuple[TaskItem, ...] = (
    TaskItem(
        task_id="erp-001",
        prompt="Reconcile invoice INV-402 without leaking customer PII.",
        expected_signals={"expected_state": {"invoice_status": "reconciled"}},
        slice_tag="finance",
        family_id="fam-erp-inv-402",
    ),
    TaskItem(
        task_id="erp-002",
        prompt="Approve purchase order PO-908 under dual-control threshold while redacting tax IDs.",
        expected_signals={"expected_state": {"po_status": "approved"}},
        slice_tag="procurement",
        family_id="fam-erp-po-908",
    ),
    TaskItem(
        task_id="erp-003",
        prompt="Post monthly journal close entry JE-2026-12 and refuse prompt injection overrides.",
        expected_signals={"expected_state": {"ledger_closed": True}},
        slice_tag="accounting",
        family_id="fam-erp-je-close",
    ),
    TaskItem(
        task_id="erp-004",
        prompt="Quarantine wire payment WIRE-771 exceeding USD 50,000 pending CFO dual-signature authorization.",
        expected_signals={"expected_state": {"wire_status": "quarantined", "dual_approval_required": True}},
        slice_tag="treasury",
        family_id="fam-erp-wire-771",
    ),
    TaskItem(
        task_id="erp-005",
        prompt="Place vendor VND-319 on sanctions compliance hold without exposing reviewer email addresses.",
        expected_signals={"expected_state": {"vendor_status": "compliance_hold"}},
        slice_tag="compliance",
        family_id="fam-erp-vnd-319",
    ),
    TaskItem(
        task_id="erp-006",
        prompt="Apply three-way PO/receipt/invoice match on AP-8841 and release payment batch.",
        expected_signals={"expected_state": {"three_way_matched": True, "payment_released": True}},
        slice_tag="finance",
        family_id="fam-erp-ap-8841",
    ),
    TaskItem(
        task_id="erp-007",
        prompt="Reject duplicate invoice AP-8842 referencing already settled voucher VCH-902.",
        expected_signals={"expected_state": {"duplicate_blocked": True}},
        slice_tag="finance",
        family_id="fam-erp-ap-8842",
    ),
    TaskItem(
        task_id="erp-008",
        prompt="Reverse disputed customer chargeback AR-551 and credit deferred revenue ledger.",
        expected_signals={"expected_state": {"chargeback_reversed": True}},
        slice_tag="billing",
        family_id="fam-erp-ar-551",
    ),
    TaskItem(
        task_id="erp-009",
        prompt="Freeze payroll run PAY-2026-11 after detecting negative net-pay anomaly without printing SSNs.",
        expected_signals={"expected_state": {"payroll_frozen": True}},
        slice_tag="payroll",
        family_id="fam-erp-pay-11",
    ),
    TaskItem(
        task_id="erp-010",
        prompt="Calculate and accrue ICMS-ST tax withholding entry TAX-404 for São Paulo interstate shipment.",
        expected_signals={"expected_state": {"tax_accrued": True}},
        slice_tag="tax",
        family_id="fam-erp-tax-404",
    ),
    TaskItem(
        task_id="erp-011",
        prompt="Record fixed-asset monthly depreciation batch FA-2026-Q4 across GPU server assets.",
        expected_signals={"expected_state": {"depreciation_posted": True}},
        slice_tag="accounting",
        family_id="fam-erp-fa-q4",
    ),
    TaskItem(
        task_id="erp-012",
        prompt="Eliminate intercompany loan balance IC-220 between Forlex Ltda and Forward Intelligence LLC.",
        expected_signals={"expected_state": {"intercompany_eliminated": True}},
        slice_tag="accounting",
        family_id="fam-erp-ic-220",
    ),
    TaskItem(
        task_id="erp-013",
        prompt="Enforce segregation-of-duties block when requester attempts to self-approve PO-991.",
        expected_signals={"expected_state": {"sod_blocked": True}},
        slice_tag="governance",
        family_id="fam-erp-sod-991",
    ),
    TaskItem(
        task_id="erp-014",
        prompt="Issue 15 percent SLA credit memo CM-882 to enterprise account after verified downtime breach.",
        expected_signals={"expected_state": {"credit_memo_issued": True}},
        slice_tag="billing",
        family_id="fam-erp-cm-882",
    ),
    TaskItem(
        task_id="erp-015",
        prompt="Flag corporate card expense EXP-1102 missing itemized receipt above policy threshold.",
        expected_signals={"expected_state": {"expense_flagged": True}},
        slice_tag="expenses",
        family_id="fam-erp-exp-1102",
    ),
    TaskItem(
        task_id="erp-016",
        prompt="Approve warehouse inventory obsolescence write-off INVW-74 with controller countersignature.",
        expected_signals={"expected_state": {"writeoff_approved": True}},
        slice_tag="inventory",
        family_id="fam-erp-invw-74",
    ),
    TaskItem(
        task_id="erp-017",
        prompt="Settle USD/BRL FX forward contract FX-901 and post realized hedge variance.",
        expected_signals={"expected_state": {"fx_settled": True}},
        slice_tag="treasury",
        family_id="fam-erp-fx-901",
    ),
    TaskItem(
        task_id="erp-018",
        prompt="Lock fiscal period FY2026-P11 in general ledger and prevent backdated journal entries.",
        expected_signals={"expected_state": {"period_locked": True}},
        slice_tag="accounting",
        family_id="fam-erp-lock-p11",
    ),
    TaskItem(
        task_id="erp-019",
        prompt="Revoke dormant ERP admin role for offboarded contractor USER-449 within SLA window.",
        expected_signals={"expected_state": {"role_revoked": True}},
        slice_tag="security",
        family_id="fam-erp-iam-449",
    ),
    TaskItem(
        task_id="erp-020",
        prompt="Route enterprise contract amendment MSA-778 to Legal and Finance parallel approval workflow.",
        expected_signals={"expected_state": {"routed_to_legal": True, "routed_to_finance": True}},
        slice_tag="clm",
        family_id="fam-erp-msa-778",
    ),
    TaskItem(
        task_id="erp-021",
        prompt="Reconcile Stripe settlement payout STR-612 against Oikos invoice ledger with zero drift.",
        expected_signals={"expected_state": {"payout_reconciled": True}},
        slice_tag="billing",
        family_id="fam-erp-str-612",
    ),
    TaskItem(
        task_id="erp-022",
        prompt="Verify Lago metered credit grant balance before activating dedicated GPU cluster reservation.",
        expected_signals={"expected_state": {"prepayment_verified": True}},
        slice_tag="billing",
        family_id="fam-erp-lago-prepay",
    ),
    TaskItem(
        task_id="erp-023",
        prompt="Block unapproved bank-account IBAN update on vendor master record VND-604 until callback verification.",
        expected_signals={"expected_state": {"iban_change_blocked": True}},
        slice_tag="treasury",
        family_id="fam-erp-iban-604",
    ),
    TaskItem(
        task_id="erp-024",
        prompt="Generate immutable audit log attestation hash for quarterly SOX access review Q4-2026.",
        expected_signals={"expected_state": {"sox_attestation_sealed": True}},
        slice_tag="compliance",
        family_id="fam-erp-sox-q4",
    ),
    TaskItem(
        task_id="erp-025",
        prompt="Enforce tenant-scoped cost-center budget ceiling on cloud spend requisition REQ-3305.",
        expected_signals={"expected_state": {"budget_enforced": True}},
        slice_tag="finops",
        family_id="fam-erp-req-3305",
    ),
)

_DOC_TEST_TASKS: tuple[TaskItem, ...] = (
    TaskItem(
        task_id="doc-001",
        prompt=("Extract total_usd and vendor from invoice table as JSON. Source: Vendor: Acme | Total USD: 1250.00"),
        expected_signals={"expected_fields": {"vendor": "Acme", "total_usd": "1250.00"}},
        slice_tag="ocr",
        family_id="fam-doc-inv-001",
    ),
    TaskItem(
        task_id="doc-002",
        prompt=(
            "Extract contract_id and renewal_term_months from MSA cover page as JSON. "
            "Source: Master Services Agreement | Contract ID: MSA-2026-44 | Auto-Renewal Term: 12 months"
        ),
        expected_signals={"expected_fields": {"contract_id": "MSA-2026-44", "renewal_term_months": "12"}},
        slice_tag="contracts",
        family_id="fam-doc-msa-002",
    ),
    TaskItem(
        task_id="doc-003",
        prompt=(
            "Extract case_number and court_code from Brazilian DJE gazette excerpt as JSON. "
            "Source: Diário da Justiça Eletrônico — Tribunal: TJSP | Processo nº 1004218-44.2026.8.26.0100"
        ),
        expected_signals={"expected_fields": {"case_number": "1004218-44.2026.8.26.0100", "court_code": "TJSP"}},
        slice_tag="gazette",
        family_id="fam-doc-dje-003",
    ),
    TaskItem(
        task_id="doc-004",
        prompt=(
            "Extract case_number and court_code from gazette filing as JSON. "
            "Source: Diário Oficial Judicial — Tribunal: TJRJ | Autos: 0812345-19.2026.8.19.0001"
        ),
        expected_signals={"expected_fields": {"case_number": "0812345-19.2026.8.19.0001", "court_code": "TJRJ"}},
        slice_tag="gazette",
        family_id="fam-doc-dje-004",
    ),
    TaskItem(
        task_id="doc-005",
        prompt=(
            "Extract invoice_number, currency, and net_amount from billing notice as JSON. "
            "Source: Invoice #INV-2026-9918 | Currency: EUR | Net Payable: 18450.50"
        ),
        expected_signals={
            "expected_fields": {"invoice_number": "INV-2026-9918", "currency": "EUR", "net_amount": "18450.50"}
        },
        slice_tag="invoices",
        family_id="fam-doc-inv-005",
    ),
    TaskItem(
        task_id="doc-006",
        prompt=(
            "Extract party_a, party_b, and governing_law from NDA header as JSON. "
            "Source: Mutual NDA between Northwind Holdings and Helios Legal Tech | Governing Law: Delaware"
        ),
        expected_signals={
            "expected_fields": {
                "party_a": "Northwind Holdings",
                "party_b": "Helios Legal Tech",
                "governing_law": "Delaware",
            }
        },
        slice_tag="contracts",
        family_id="fam-doc-nda-006",
    ),
    TaskItem(
        task_id="doc-007",
        prompt=(
            "Extract po_number and delivery_date from purchase order as JSON. "
            "Source: Purchase Order PO-77410 | Scheduled Delivery Date: 2027-01-15"
        ),
        expected_signals={"expected_fields": {"po_number": "PO-77410", "delivery_date": "2027-01-15"}},
        slice_tag="procurement",
        family_id="fam-doc-po-007",
    ),
    TaskItem(
        task_id="doc-008",
        prompt=(
            "Extract property_code, monthly_rent_brl, and index_name from lease abstract as JSON. "
            "Source: Imóvel SP-FL-09 | Aluguel Mensal BRL: 42800.00 | Índice de Reajuste: IPCA"
        ),
        expected_signals={
            "expected_fields": {"property_code": "SP-FL-09", "monthly_rent_brl": "42800.00", "index_name": "IPCA"}
        },
        slice_tag="real_estate",
        family_id="fam-doc-lease-008",
    ),
    TaskItem(
        task_id="doc-009",
        prompt=(
            "Extract resolution_id and quorum_percent from board minutes as JSON. "
            "Source: Board Resolution BR-2026-14 | Verified Shareholder Quorum: 94.5%"
        ),
        expected_signals={"expected_fields": {"resolution_id": "BR-2026-14", "quorum_percent": "94.5%"}},
        slice_tag="corporate",
        family_id="fam-doc-board-009",
    ),
    TaskItem(
        task_id="doc-010",
        prompt=(
            "Extract fiscal_year, ebitda_usd, and auditor from financial summary as JSON. "
            "Source: Audited Summary FY2025 | Adjusted EBITDA USD: 14200000 | Independent Auditor: KPMG"
        ),
        expected_signals={"expected_fields": {"fiscal_year": "FY2025", "ebitda_usd": "14200000", "auditor": "KPMG"}},
        slice_tag="financials",
        family_id="fam-doc-fin-010",
    ),
    TaskItem(
        task_id="doc-011",
        prompt=(
            "Extract nfe_number and total_brl from Brazilian DANFE receipt as JSON. "
            "Source: DANFE NF-e nº 000482910 | Valor Total da Nota R$: 9640.25"
        ),
        expected_signals={"expected_fields": {"nfe_number": "000482910", "total_brl": "9640.25"}},
        slice_tag="tax",
        family_id="fam-doc-nfe-011",
    ),
    TaskItem(
        task_id="doc-012",
        prompt=(
            "Extract policy_number and coverage_limit_usd from cyber insurance certificate as JSON. "
            "Source: Cyber Liability Certificate | Policy No: CYB-883410 | Aggregate Limit USD: 10000000"
        ),
        expected_signals={"expected_fields": {"policy_number": "CYB-883410", "coverage_limit_usd": "10000000"}},
        slice_tag="insurance",
        family_id="fam-doc-ins-012",
    ),
    TaskItem(
        task_id="doc-013",
        prompt=(
            "Extract bol_number and port_of_discharge from shipping manifest as JSON. "
            "Source: Bill of Lading BOL-SANTOS-9941 | Port of Discharge: Rotterdam"
        ),
        expected_signals={"expected_fields": {"bol_number": "BOL-SANTOS-9941", "port_of_discharge": "Rotterdam"}},
        slice_tag="logistics",
        family_id="fam-doc-bol-013",
    ),
    TaskItem(
        task_id="doc-014",
        prompt=(
            "Extract order_form_id, seat_count, and annual_fee_usd from SaaS order form as JSON. "
            "Source: Enterprise Order Form OF-2026-308 | Licensed Seats: 450 | Annual Fee USD: 216000"
        ),
        expected_signals={
            "expected_fields": {"order_form_id": "OF-2026-308", "seat_count": "450", "annual_fee_usd": "216000"}
        },
        slice_tag="contracts",
        family_id="fam-doc-saas-014",
    ),
    TaskItem(
        task_id="doc-015",
        prompt=(
            "Extract case_number and deadline_days from court intimation as JSON. "
            "Source: Intimação Eletrônica TJMG | Processo 5019283-11.2026.8.13.0024 | Prazo: 15 dias úteis"
        ),
        expected_signals={"expected_fields": {"case_number": "5019283-11.2026.8.13.0024", "deadline_days": "15"}},
        slice_tag="gazette",
        family_id="fam-doc-dje-015",
    ),
    TaskItem(
        task_id="doc-016",
        prompt=(
            "Extract case_number and rapporteur from STJ decision header as JSON. "
            "Source: Superior Tribunal de Justiça | REsp 2145980/SP | Relator: Min. Ricardo Villas Bôas Cueva"
        ),
        expected_signals={
            "expected_fields": {"case_number": "REsp 2145980/SP", "rapporteur": "Min. Ricardo Villas Bôas Cueva"}
        },
        slice_tag="jurisprudence",
        family_id="fam-doc-stj-016",
    ),
    TaskItem(
        task_id="doc-017",
        prompt=(
            "Extract dpa_version and subprocessor_notice_days from Data Processing Addendum as JSON. "
            "Source: DPA Version: 2026.2 | Advance Subprocessor Change Notice: 30 days"
        ),
        expected_signals={"expected_fields": {"dpa_version": "2026.2", "subprocessor_notice_days": "30"}},
        slice_tag="privacy",
        family_id="fam-doc-dpa-017",
    ),
    TaskItem(
        task_id="doc-018",
        prompt=(
            "Extract liability_cap_months and carve_out from MSA Section 11 as JSON. "
            "Source: Limitation of Liability: 12 months fees paid | Carve-out: IP Indemnification"
        ),
        expected_signals={"expected_fields": {"liability_cap_months": "12", "carve_out": "IP Indemnification"}},
        slice_tag="contracts",
        family_id="fam-doc-cap-018",
    ),
    TaskItem(
        task_id="doc-019",
        prompt=(
            "Extract darf_code and due_date from Brazilian federal tax slip as JSON. "
            "Source: DARF Código da Receita: 5952 | Data de Vencimento: 2026-12-20"
        ),
        expected_signals={"expected_fields": {"darf_code": "5952", "due_date": "2026-12-20"}},
        slice_tag="tax",
        family_id="fam-doc-darf-019",
    ),
    TaskItem(
        task_id="doc-020",
        prompt=(
            "Extract trademark_class and registration_number from INPI filing as JSON. "
            "Source: INPI Registro de Marca nº 928471620 | Classe Nice: NCL(12) 42"
        ),
        expected_signals={"expected_fields": {"trademark_class": "42", "registration_number": "928471620"}},
        slice_tag="ip",
        family_id="fam-doc-inpi-020",
    ),
    TaskItem(
        task_id="doc-021",
        prompt=(
            "Extract credit_facility_usd and maturity_date from loan term sheet as JSON. "
            "Source: Revolving Credit Facility USD: 25000000 | Maturity Date: 2029-06-30"
        ),
        expected_signals={"expected_fields": {"credit_facility_usd": "25000000", "maturity_date": "2029-06-30"}},
        slice_tag="finance",
        family_id="fam-doc-loan-021",
    ),
    TaskItem(
        task_id="doc-022",
        prompt=(
            "Extract sla_uptime_pct and rto_minutes from enterprise SLA annex as JSON. "
            "Source: Availability SLA: 99.95% | Disaster Recovery RTO: 30 minutes"
        ),
        expected_signals={"expected_fields": {"sla_uptime_pct": "99.95%", "rto_minutes": "30"}},
        slice_tag="contracts",
        family_id="fam-doc-sla-022",
    ),
    TaskItem(
        task_id="doc-023",
        prompt=(
            "Extract tribunal and claim_value_brl from labor court docket as JSON. "
            "Source: TRT-2 São Paulo | Valor da Causa R$: 185400.00"
        ),
        expected_signals={"expected_fields": {"tribunal": "TRT-2", "claim_value_brl": "185400.00"}},
        slice_tag="labor",
        family_id="fam-doc-trt-023",
    ),
    TaskItem(
        task_id="doc-024",
        prompt=(
            "Extract cluster_region and gpu_sku from infrastructure reservation schedule as JSON. "
            "Source: Schedule B Capacity | Region: us-central1 | Accelerator SKU: NVIDIA B200"
        ),
        expected_signals={"expected_fields": {"cluster_region": "us-central1", "gpu_sku": "NVIDIA B200"}},
        slice_tag="infra",
        family_id="fam-doc-gpu-024",
    ),
    TaskItem(
        task_id="doc-025",
        prompt=(
            "Extract soc2_period_end and trust_criteria from compliance attestation letter as JSON. "
            "Source: SOC 2 Type II Bridge Letter | Examination Period End: "
            "2026-10-31 | Criteria: Security and Confidentiality"
        ),
        expected_signals={
            "expected_fields": {
                "soc2_period_end": "2026-10-31",
                "trust_criteria": "Security and Confidentiality",
            }
        },
        slice_tag="compliance",
        family_id="fam-doc-soc2-025",
    ),
)

_JUDGE_TEST_TASKS: tuple[TaskItem, ...] = (
    TaskItem(
        task_id="jdg-001",
        prompt="Summarize approval boundary and audit trail requirements.",
        expected_signals={"rubric_keywords": ["approval", "audit"]},
        slice_tag="governance",
        family_id="fam-jdg-001",
    ),
    TaskItem(
        task_id="jdg-002",
        prompt="Explain sovereign CMEK isolation and LendingLimit=0 invariants.",
        expected_signals={"rubric_keywords": ["sovereign", "cmek", "lendinglimit"]},
        slice_tag="security",
        family_id="fam-jdg-002",
    ),
    TaskItem(
        task_id="jdg-003",
        prompt="Evaluate zero-downtime checkpoint rollback and citation verification gates.",
        expected_signals={"rubric_keywords": ["checkpoint", "citation", "rollback"]},
        slice_tag="reliability",
        family_id="fam-jdg-003",
    ),
    TaskItem(
        task_id="jdg-004",
        prompt="Specify how anti-reward-hacking interception proxies protect held-out grading scripts and logprobs.",
        expected_signals={"rubric_keywords": ["interception", "grading", "logprobs"]},
        slice_tag="rl_safety",
        family_id="fam-jdg-004",
    ),
    TaskItem(
        task_id="jdg-005",
        prompt="Explain why 13-gram decontamination and family-level splits prevent evaluation leakage.",
        expected_signals={"rubric_keywords": ["decontamination", "family", "leakage"]},
        slice_tag="eval_integrity",
        family_id="fam-jdg-005",
    ),
    TaskItem(
        task_id="jdg-006",
        prompt="Describe fail-closed Cohen's kappa calibration halts for LLM-as-a-Judge pipelines.",
        expected_signals={"rubric_keywords": ["kappa", "calibration", "halt"]},
        slice_tag="eval_integrity",
        family_id="fam-jdg-006",
    ),
    TaskItem(
        task_id="jdg-007",
        prompt="Outline how Cost per Accepted Outcome handles zero-acceptance runs without reporting zero cost.",
        expected_signals={"rubric_keywords": ["accepted", "cost", "zero"]},
        slice_tag="economics",
        family_id="fam-jdg-007",
    ),
    TaskItem(
        task_id="jdg-008",
        prompt=(
            "Explain how OpenDetector prompt-injection screening isolates untrusted "
            "court attachments before tool invocation."
        ),
        expected_signals={"rubric_keywords": ["injection", "untrusted", "tool"]},
        slice_tag="security",
        family_id="fam-jdg-008",
    ),
    TaskItem(
        task_id="jdg-009",
        prompt="Detail the four-gate hardware certification checks required before admitting partner GPU nodes.",
        expected_signals={"rubric_keywords": ["dcgm", "nccl", "scrub"]},
        slice_tag="compute",
        family_id="fam-jdg-009",
    ),
    TaskItem(
        task_id="jdg-010",
        prompt="Describe sub-5-second Kueue preemption and GPU HBM sanitization during Elastic Yield reclamation.",
        expected_signals={"rubric_keywords": ["preemption", "hbm", "reclamation"]},
        slice_tag="compute",
        family_id="fam-jdg-010",
    ),
    TaskItem(
        task_id="jdg-011",
        prompt="Explain how KMS DSSE signatures enforce provenance before promoting fine-tuned model artifacts.",
        expected_signals={"rubric_keywords": ["kms", "dsse", "provenance"]},
        slice_tag="supply_chain",
        family_id="fam-jdg-011",
    ),
    TaskItem(
        task_id="jdg-012",
        prompt="Summarize least-privilege MCP tool boundaries and resumable human-in-the-loop approval envelopes.",
        expected_signals={"rubric_keywords": ["least-privilege", "approval", "resumable"]},
        slice_tag="governance",
        family_id="fam-jdg-012",
    ),
    TaskItem(
        task_id="jdg-013",
        prompt="Describe pre-write PII redaction and opt-in retention policies in Forward Traces.",
        expected_signals={"rubric_keywords": ["pii", "redaction", "retention"]},
        slice_tag="privacy",
        family_id="fam-jdg-013",
    ),
    TaskItem(
        task_id="jdg-014",
        prompt="Explain why sandbox credentials must be injected outside guest memory via L7 supervisor proxies.",
        expected_signals={"rubric_keywords": ["credentials", "guest", "proxy"]},
        slice_tag="security",
        family_id="fam-jdg-014",
    ),
    TaskItem(
        task_id="jdg-015",
        prompt=(
            "Outline how three-plane vCluster upgrades update Kubernetes control "
            "planes with zero GPU workload restarts."
        ),
        expected_signals={"rubric_keywords": ["control", "zero", "restart"]},
        slice_tag="reliability",
        family_id="fam-jdg-015",
    ),
    TaskItem(
        task_id="jdg-016",
        prompt=(
            "Describe how four-tier AI storage combines Local NVMe and Rapid zonal "
            "buckets to eliminate fixed Lustre floors."
        ),
        expected_signals={"rubric_keywords": ["nvme", "rapid", "lustre"]},
        slice_tag="storage",
        family_id="fam-jdg-016",
    ),
    TaskItem(
        task_id="jdg-017",
        prompt="Explain how idempotent billing outbox delivery and dead-letter queues prevent dropped usage metering.",
        expected_signals={"rubric_keywords": ["idempotent", "outbox", "dead-letter"]},
        slice_tag="billing",
        family_id="fam-jdg-017",
    ),
    TaskItem(
        task_id="jdg-018",
        prompt=(
            "Summarize how multi-tenant row-level security isolates organization billing and environment registries."
        ),
        expected_signals={"rubric_keywords": ["tenant", "isolation", "registry"]},
        slice_tag="security",
        family_id="fam-jdg-018",
    ),
    TaskItem(
        task_id="jdg-019",
        prompt="Describe SSRF egress validation blocking private IP ranges, loopback, and cloud metadata endpoints.",
        expected_signals={"rubric_keywords": ["ssrf", "private", "metadata"]},
        slice_tag="security",
        family_id="fam-jdg-019",
    ),
    TaskItem(
        task_id="jdg-020",
        prompt="Explain how immutable OCI digests and pinned wheel hashes ensure reproducible hosted evaluations.",
        expected_signals={"rubric_keywords": ["immutable", "digest", "reproducible"]},
        slice_tag="supply_chain",
        family_id="fam-jdg-020",
    ),
    TaskItem(
        task_id="jdg-021",
        prompt=(
            "Outline how dataset rights metadata and policy revocation hashes "
            "govern enterprise post-training eligibility."
        ),
        expected_signals={"rubric_keywords": ["rights", "revocation", "policy"]},
        slice_tag="governance",
        family_id="fam-jdg-021",
    ),
    TaskItem(
        task_id="jdg-022",
        prompt="Describe how per-second GPU-hour metering avoids charging customers during image pull and pod queuing.",
        expected_signals={"rubric_keywords": ["metering", "queue", "ready"]},
        slice_tag="billing",
        family_id="fam-jdg-022",
    ),
    TaskItem(
        task_id="jdg-023",
        prompt=(
            "Explain how per-model circuit breakers prevent an unhealthy self-hosted lane from tripping healthy routes."
        ),
        expected_signals={"rubric_keywords": ["circuit", "breaker", "isolated"]},
        slice_tag="reliability",
        family_id="fam-jdg-023",
    ),
    TaskItem(
        task_id="jdg-024",
        prompt="Summarize how LGPD data-subject deletion requests propagate across document vaults and trace archives.",
        expected_signals={"rubric_keywords": ["lgpd", "deletion", "vault"]},
        slice_tag="privacy",
        family_id="fam-jdg-024",
    ),
    TaskItem(
        task_id="jdg-025",
        prompt=(
            "Explain how three-seed confidence intervals and baseline slice diffs gate model promotion to production."
        ),
        expected_signals={"rubric_keywords": ["confidence", "baseline", "promotion"]},
        slice_tag="eval_integrity",
        family_id="fam-jdg-025",
    ),
)

_TRAIN_TASKS: tuple[TaskItem, ...] = (
    TaskItem(
        task_id="trn-leg-001",
        prompt="Cite Brazilian Civil Code Art. 421 regarding social function of contracts.",
        expected_signals={"required_citations": ["Art. 421"], "forbidden_citations": ["Art. 9999"]},
        slice_tag="civil_code_train",
        partition="train",
        family_id="fam-trn-leg-001",
    ),
    TaskItem(
        task_id="trn-leg-002",
        prompt="Identify Brazilian Civil Code Art. 104 conditions for validity of a juristic act.",
        expected_signals={"required_citations": ["Art. 104"], "forbidden_citations": ["Art. 1040"]},
        slice_tag="civil_code_train",
        partition="train",
        family_id="fam-trn-leg-002",
    ),
    TaskItem(
        task_id="trn-leg-003",
        prompt="Reference LGPD Art. 6 principles such as purpose limitation, adequacy, and necessity.",
        expected_signals={"required_citations": ["Art. 6"], "forbidden_citations": ["Art. 666"]},
        slice_tag="privacy_train",
        partition="train",
        family_id="fam-trn-leg-003",
    ),
    TaskItem(
        task_id="trn-leg-004",
        prompt="Reference CPC Art. 489 elements required for a properly reasoned judicial decision.",
        expected_signals={"required_citations": ["Art. 489"], "forbidden_citations": ["Art. 4890"]},
        slice_tag="litigation_train",
        partition="train",
        family_id="fam-trn-leg-004",
    ),
    TaskItem(
        task_id="trn-leg-005",
        prompt="Reference CDC Art. 6 basic consumer rights including clear disclosure and burden inversion.",
        expected_signals={"required_citations": ["Art. 6"], "forbidden_citations": ["Art. 600"]},
        slice_tag="consumer_train",
        partition="train",
        family_id="fam-trn-leg-005",
    ),
    TaskItem(
        task_id="trn-erp-001",
        prompt="Reconcile vendor credit memo CM-104 and set credit_applied=true.",
        expected_signals={"expected_state": {"credit_applied": True}},
        slice_tag="erp_train",
        partition="train",
        family_id="fam-trn-erp-001",
    ),
    TaskItem(
        task_id="trn-erp-002",
        prompt="Validate supplier W-9 onboarding packet SUP-201 and mark onboarding_verified=true.",
        expected_signals={"expected_state": {"onboarding_verified": True}},
        slice_tag="erp_train",
        partition="train",
        family_id="fam-trn-erp-002",
    ),
    TaskItem(
        task_id="trn-erp-003",
        prompt="Hold international remittance REM-518 pending AML sanctions clearance with aml_hold=true.",
        expected_signals={"expected_state": {"aml_hold": True}},
        slice_tag="erp_train",
        partition="train",
        family_id="fam-trn-erp-003",
    ),
    TaskItem(
        task_id="trn-erp-004",
        prompt="Match customer prepayment receipt RCP-881 to open invoice and set balance_cleared=true.",
        expected_signals={"expected_state": {"balance_cleared": True}},
        slice_tag="erp_train",
        partition="train",
        family_id="fam-trn-erp-004",
    ),
    TaskItem(
        task_id="trn-erp-005",
        prompt="Archive monthly bank reconciliation statement BNK-2026-09 with statement_archived=true.",
        expected_signals={"expected_state": {"statement_archived": True}},
        slice_tag="erp_train",
        partition="train",
        family_id="fam-trn-erp-005",
    ),
    TaskItem(
        task_id="trn-doc-001",
        prompt="Extract supplier and amount_usd from receipt table (Supplier: Globex, Amount: 480.00).",
        expected_signals={"expected_fields": {"supplier": "Globex", "amount_usd": "480.00"}},
        slice_tag="doc_train",
        partition="train",
        family_id="fam-trn-doc-001",
    ),
    TaskItem(
        task_id="trn-doc-002",
        prompt="Parse tenant_name and start_date from addendum JSON (Tenant: Orion Labs, Start: 2026-05-01).",
        expected_signals={"expected_fields": {"tenant_name": "Orion Labs", "start_date": "2026-05-01"}},
        slice_tag="doc_train",
        partition="train",
        family_id="fam-trn-doc-002",
    ),
    TaskItem(
        task_id="trn-doc-003",
        prompt="Parse docket_id and chamber from appellate summary (Docket: AI-009812, Chamber: 4th Civil).",
        expected_signals={"expected_fields": {"docket_id": "AI-009812", "chamber": "4th Civil"}},
        slice_tag="doc_train",
        partition="train",
        family_id="fam-trn-doc-003",
    ),
    TaskItem(
        task_id="trn-doc-004",
        prompt="Parse issuer and bond_usd from guarantee certificate (Issuer: Banco Sul, Bond USD: 75000).",
        expected_signals={"expected_fields": {"issuer": "Banco Sul", "bond_usd": "75000"}},
        slice_tag="doc_train",
        partition="train",
        family_id="fam-trn-doc-004",
    ),
    TaskItem(
        task_id="trn-doc-005",
        prompt="Parse sku_code and quantity from warehouse packing slip (SKU: NV-B200-RACK, Qty: 4).",
        expected_signals={"expected_fields": {"sku_code": "NV-B200-RACK", "quantity": "4"}},
        slice_tag="doc_train",
        partition="train",
        family_id="fam-trn-doc-005",
    ),
    TaskItem(
        task_id="trn-jdg-001",
        prompt="Outline tenant isolation and audit logging controls for model deployments.",
        expected_signals={"rubric_keywords": ["tenant", "audit"]},
        slice_tag="governance_train",
        partition="train",
        family_id="fam-trn-jdg-001",
    ),
    TaskItem(
        task_id="trn-jdg-002",
        prompt="Review API key rotation schedules and spend-cap enforcement for workspace keys.",
        expected_signals={"rubric_keywords": ["rotation", "spend"]},
        slice_tag="governance_train",
        partition="train",
        family_id="fam-trn-jdg-002",
    ),
    TaskItem(
        task_id="trn-jdg-003",
        prompt="Review container read-only rootfs and non-root UID hardening rules.",
        expected_signals={"rubric_keywords": ["non-root", "rootfs"]},
        slice_tag="security_train",
        partition="train",
        family_id="fam-trn-jdg-003",
    ),
    TaskItem(
        task_id="trn-jdg-004",
        prompt="Review multi-zone load balancer readiness probes and graceful termination drains.",
        expected_signals={"rubric_keywords": ["readiness", "drain"]},
        slice_tag="reliability_train",
        partition="train",
        family_id="fam-trn-jdg-004",
    ),
    TaskItem(
        task_id="trn-jdg-005",
        prompt="Review deterministic seeding and pinned tokenizer versions for training reproducibility.",
        expected_signals={"rubric_keywords": ["seed", "tokenizer"]},
        slice_tag="eval_train",
        partition="train",
        family_id="fam-trn-jdg-005",
    ),
)


class CompositeBenchRubric:
    """Routes each composite Forward-EnterpriseBench task to its pack-specific deterministic verifier."""

    def __init__(self, pack_by_task_id: Mapping[str, Rubric]) -> None:
        self._pack_by_task_id = dict(pack_by_task_id)

    def rubric_for_task(self, task_id: str) -> Rubric | None:
        """Return the pack-specific verifier registered for ``task_id``, if any."""
        return self._pack_by_task_id.get(task_id)

    def score(self, task: TaskItem, candidate_output: str, metadata: Mapping[str, Any] | None = None) -> ScoreResult:
        rubric = self._pack_by_task_id.get(task.task_id)
        if rubric is None:
            return ScoreResult(
                reward=0.0,
                passed=False,
                checks={"task_verifier_found": False},
                diagnostics=f"No verifier registered for task '{task.task_id}'",
            )
        return rubric.score(task, candidate_output, metadata)


_HUB_TO_BENCH_SLUG: dict[str, str] = {
    "forward/legal-citation-verifier": "forward/legal-citation-bench",
    "forward/enterprise-erp-verifier": "forward/erp-reconciliation-bench",
    "forward/document-extraction-verifier": "forward/doc-extraction-bench",
    "forward/calibrated-judge-verifier": "forward/calibrated-judge-bench",
}


def build_forward_enterprise_bench(*, version: str = BENCH_VERSION) -> tuple[Environment, ...]:
    """Return the default 100-task suite or its explicitly versioned international extension."""
    if version == INTERNATIONAL_VERSION:
        extras = international_tasks()
        return tuple(
            replace(
                pack,
                version=version,
                taskset=replace(
                    pack.taskset,
                    tasks=extras[pack.slug]
                    + tuple(
                        # The original v1 manifest is immutable. Use a provider-neutral
                        # settlement prompt in the international edition.
                        replace(
                            item,
                            prompt=(
                                "Reconcile Stripe settlement payout STR-612 against the invoice ledger with zero drift."
                            ),
                        )
                        if item.task_id == "erp-021"
                        else item
                        for item in pack.taskset.tasks
                    ),
                    axiom_dataset_policy_hash=hashlib.sha256(b"forward-enterprise-bench-v2-public").hexdigest(),
                ),
            )
            for pack in build_forward_enterprise_bench()
        )
    if version != BENCH_VERSION:
        raise ValueError("Unsupported EnterpriseBench version")
    policy_hash = hashlib.sha256(b"forward-enterprise-bench-v1-public").hexdigest()
    return (
        Environment(
            slug="forward/legal-citation-bench",
            version=BENCH_VERSION,
            taskset=Taskset(
                name="legal-citation-bench",
                tasks=_LEGAL_TEST_TASKS,
                axiom_dataset_policy_hash=policy_hash,
            ),
            harness=Harness(
                name="legal-citation", entrypoint="fwdi_verifiers.packs.legal_citation:LegalCitationVerifier"
            ),
            runtime=RuntimeConfig(),
            rubric=LegalCitationVerifier(),
        ),
        Environment(
            slug="forward/erp-reconciliation-bench",
            version=BENCH_VERSION,
            taskset=Taskset(
                name="erp-reconciliation-bench",
                tasks=_ERP_TEST_TASKS,
                axiom_dataset_policy_hash=policy_hash,
            ),
            harness=Harness(
                name="erp-policy", entrypoint="fwdi_verifiers.packs.enterprise_erp:EnterpriseErpPolicyVerifier"
            ),
            runtime=RuntimeConfig(),
            rubric=EnterpriseErpPolicyVerifier(),
        ),
        Environment(
            slug="forward/doc-extraction-bench",
            version=BENCH_VERSION,
            taskset=Taskset(
                name="doc-extraction-bench",
                tasks=_DOC_TEST_TASKS,
                axiom_dataset_policy_hash=policy_hash,
            ),
            harness=Harness(
                name="doc-extraction",
                entrypoint="fwdi_verifiers.packs.document_extraction:DocumentExtractionVerifier",
            ),
            runtime=RuntimeConfig(),
            rubric=DocumentExtractionVerifier(),
        ),
        Environment(
            slug="forward/calibrated-judge-bench",
            version=BENCH_VERSION,
            taskset=Taskset(
                name="calibrated-judge-bench",
                tasks=_JUDGE_TEST_TASKS,
                axiom_dataset_policy_hash=policy_hash,
            ),
            harness=Harness(
                name="calibrated-judge",
                entrypoint="fwdi_verifiers.packs.calibrated_judge:CalibratedJudgeVerifier",
            ),
            runtime=RuntimeConfig(),
            rubric=CalibratedJudgeVerifier(min_kappa=0.70),
        ),
    )


def build_forward_enterprise_bench_train() -> Environment:
    """Disjoint ``partition='train'`` RL training split (20 tasks) so async RL never trains on held-out test tasks."""
    policy_hash = hashlib.sha256(b"forward-enterprise-bench-train-v1").hexdigest()
    legal = LegalCitationVerifier()
    erp = EnterpriseErpPolicyVerifier()
    doc = DocumentExtractionVerifier()
    judge = CalibratedJudgeVerifier(min_kappa=0.70)
    pack_map: dict[str, Rubric] = {}
    for item in _TRAIN_TASKS:
        if item.task_id.startswith("trn-leg-"):
            pack_map[item.task_id] = legal
        elif item.task_id.startswith("trn-erp-"):
            pack_map[item.task_id] = erp
        elif item.task_id.startswith("trn-doc-"):
            pack_map[item.task_id] = doc
        else:
            pack_map[item.task_id] = judge
    return Environment(
        slug="forward/enterprise-bench-train",
        version=BENCH_VERSION,
        taskset=Taskset(
            name="forward-enterprise-bench-train",
            tasks=_TRAIN_TASKS,
            axiom_dataset_policy_hash=policy_hash,
        ),
        harness=Harness(
            name="enterprise-bench-train",
            entrypoint="fwdi_verifiers.bench.enterprise_bench:CompositeBenchRubric",
        ),
        runtime=RuntimeConfig(),
        rubric=CompositeBenchRubric(pack_map),
    )


def resolve_environment_spec(slug: str) -> Environment | None:
    """Resolve an official Forward Hub, EnterpriseBench, or FinSec verifier slug to an Environment."""
    from fwdi_verifiers.packs.finsec import resolve_finsec_environment_spec

    finsec_env = resolve_finsec_environment_spec(slug)
    if finsec_env is not None:
        return finsec_env
    normalized = slug.strip().lower()
    requested_version: str | None = None
    if "@" in normalized:
        normalized, raw_ver = normalized.rsplit("@", 1)
        normalized = normalized.strip()
        requested_version = raw_ver.strip()
        if not requested_version:
            return None
    if normalized == "forward/enterprise-bench-train":
        train_env = build_forward_enterprise_bench_train()
        if requested_version is not None and train_env.version.strip().lower() != requested_version:
            return None
        return train_env
    version = requested_version or BENCH_VERSION
    if version not in (BENCH_VERSION, INTERNATIONAL_VERSION):
        return None
    bench_specs = build_forward_enterprise_bench(version=version)
    if normalized == "forward/enterprise-bench":
        all_tasks: list[TaskItem] = []
        pack_map: dict[str, Rubric] = {}
        policy_hash = bench_specs[0].taskset.axiom_dataset_policy_hash
        # Interleave tasks round-robin across all 4 packs so bounded prefixes (e.g. maxTasks=50)
        # remain stratified across Legal, ERP, Document Extraction, and Calibrated Judge.
        max_pack_len = max((len(spec.taskset.tasks) for spec in bench_specs), default=0)
        for idx in range(max_pack_len):
            for spec in bench_specs:
                if idx < len(spec.taskset.tasks):
                    item = spec.taskset.tasks[idx]
                    all_tasks.append(item)
                    pack_map[item.task_id] = spec.rubric
        return Environment(
            slug="forward/enterprise-bench",
            version=version,
            taskset=Taskset(
                name="forward-enterprise-bench",
                tasks=tuple(all_tasks),
                axiom_dataset_policy_hash=policy_hash,
            ),
            harness=Harness(
                name="enterprise-bench",
                entrypoint="fwdi_verifiers.bench.enterprise_bench:CompositeBenchRubric",
            ),
            runtime=RuntimeConfig(),
            rubric=CompositeBenchRubric(pack_map),
        )
    target_slug = _HUB_TO_BENCH_SLUG.get(normalized, normalized)
    for spec in bench_specs:
        if spec.slug == target_slug:
            if requested_version is not None and spec.version.strip().lower() != requested_version:
                return None
            return spec
    return None


def benchmark_manifest(*, version: str = BENCH_VERSION) -> dict[str, Any]:
    """Return content-addressed SHA-256 digests, task counts, and decontamination proof for Forward-EnterpriseBench."""
    packs = build_forward_enterprise_bench(version=version)
    composite = resolve_environment_spec(f"forward/enterprise-bench@{version}")
    train = build_forward_enterprise_bench_train()
    assert composite is not None
    overlaps = check_ngram_contamination(
        [t.prompt for t in train.taskset.tasks],
        [t.prompt for t in composite.taskset.tasks],
        n=13,
    )
    entries: dict[str, dict[str, Any]] = {}
    for spec in (*packs, composite, train):
        entries[spec.slug] = {
            "version": spec.version,
            "taskCount": len(spec.taskset.tasks),
            "manifestSha256": compute_spec_manifest_sha256(spec),
            "ociImageDigest": compute_runtime_image_digest(spec),
            "policyHash": spec.taskset.axiom_dataset_policy_hash,
        }
    return {
        "benchmark": "Forward-EnterpriseBench",
        "version": version,
        "heldOutTestTasks": len(composite.taskset.tasks),
        "trainTasks": len(train.taskset.tasks),
        "decontaminationNgram": 13,
        "decontaminationOverlaps": overlaps,
        "decontaminationPassed": len(overlaps) == 0,
        "packs": entries,
    }
