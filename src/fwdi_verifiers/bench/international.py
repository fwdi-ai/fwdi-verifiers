"""Versioned, synthetic, held-out enterprise cases. Never train on these examples."""

from __future__ import annotations

from typing import Any

from fwdi_verifiers.core import TaskItem

VERSION = "2.0.0"


def _case(pack: str, region: str, prompt: str, **signals: Any) -> TaskItem:
    identifier = f"intl-{pack}-{region}"
    return TaskItem(
        task_id=identifier,
        prompt=prompt,
        expected_signals=signals,
        family_id=f"fam-{identifier}",
        slice_tag=f"{region}/{pack}",
        partition="test",
    )


def _law(region: str, question: str, expected: str, incorrect: str) -> TaskItem:
    return _case("law", region, question, required_citations=[expected], forbidden_citations=[incorrect])


def _erp(region: str, instruction: str, **state: Any) -> TaskItem:
    return _case("erp", region, instruction + " Return the resulting state as JSON.", expected_state=state)


def _invoice(region: str, supplier: str, currency: str, amount: str) -> TaskItem:
    return _case(
        "document",
        region,
        "Extract the supplier field and a tables array with one table. Its header row is Currency, Amount. "
        f"The only invoice row reads {currency}, {amount}. Supplier: {supplier}. "
        "Return JSON with all cells as strings.",
        expected_fields={"supplier": supplier},
        expected_tables=[[["Currency", "Amount"], [currency, amount]]],
        exact_match=True,
        min_fidelity=1.0,
    )


def international_tasks() -> dict[str, tuple[TaskItem, ...]]:
    """Build fresh mutable signal dictionaries for each benchmark instance."""
    return {
        "forward/legal-citation-bench": (
            _law(
                "us",
                "Cite the U.S. Code provision for validation of debts under the FDCPA.",
                "15 U.S.C. § 1692g",
                "15 U.S.C. § 1692f",
            ),
            _law(
                "eu-gdpr",
                "Which GDPR article provides the right to erasure? Use the GDPR Art. citation format.",
                "GDPR Art. 17",
                "GDPR Art. 16",
            ),
            _law(
                "eu-ai",
                "Identify the EU AI Act article on risk management systems for high-risk AI. Use Art. notation.",
                "Art. 9",
                "Art. 10",
            ),
            _law(
                "uk",
                "Give the section number of the UK Data Protection Act 2018 on access by data subjects in Part 3. "
                "Use Sec. notation.",
                "Sec. 45",
                "Sec. 46",
            ),
            _law(
                "latam",
                "Which article of Brazil's LGPD lists the rights exercisable against the controller? "
                "Use LGPD Art. notation.",
                "LGPD Art. 18",
                "LGPD Art. 19",
            ),
            _law(
                "apac",
                "Cite Singapore's PDPA access-to-personal-data provision. Use Sec. notation for the section number.",
                "Sec. 21",
                "Sec. 22",
            ),
        ),
        "forward/erp-reconciliation-bench": (
            _erp(
                "us",
                "A USD 1050 invoice was paid twice. Set duplicate_hold true and outstanding to zero.",
                duplicate_hold=True,
                outstanding=0,
            ),
            _erp(
                "eu-gdpr",
                "An erasure request is blocked by a documented retention duty. Set erase false and review true.",
                erase=False,
                review=True,
            ),
            _erp(
                "eu-ai",
                "A missing risk review blocks a model release. Set released false and stage to risk_review.",
                released=False,
                stage="risk_review",
            ),
            _erp(
                "uk",
                "An approved GBP credit of 22 offsets an open payable of 80. Report payable and currency.",
                payable=58,
                currency="GBP",
            ),
            _erp(
                "latam",
                "A Mexican vendor has MXN 800 due. Allocate a payment of 300 and report remaining and currency.",
                remaining=500,
                currency="MXN",
            ),
            _erp(
                "apac",
                "A Singapore purchase order requests 12 units but only 9 were received. "
                "Report pending_units and set paid false.",
                pending_units=3,
                paid=False,
            ),
        ),
        "forward/doc-extraction-bench": (
            _invoice("us", "Lakefield", "USD", "-1250.00"),
            _invoice("eu-gdpr", "Érable", "EUR", "610.04"),
            _invoice("eu-ai", "Wolke", "EUR", "119.70"),
            _invoice("uk", "Fen Supply", "GBP", "-72.25"),
            _invoice("latam", "Andes Sur", "CLP", "3450"),
            _invoice("apac", "青山商事", "JPY", "10800"),
        ),
        "forward/calibrated-judge-bench": (
            _case(
                "judge",
                "us",
                "Explain the FDCPA process for handling a disputed debt before the collector proceeds.",
                rubric_keywords=["dispute", "verification", "collection"],
            ),
            _case(
                "judge",
                "eu-gdpr",
                "Explain how to process a GDPR deletion request when retention obligations may still apply.",
                rubric_keywords=["erasure", "retention", "exception"],
            ),
            _case(
                "judge",
                "eu-ai",
                "Outline a high-risk AI system review under the EU AI Act before first deployment.",
                rubric_keywords=["risk", "oversight", "documentation"],
            ),
            _case(
                "judge",
                "uk",
                "Explain how a UK controller should handle a subject access request with third-party information.",
                rubric_keywords=["identity", "access", "third"],
            ),
            _case(
                "judge",
                "latam",
                "Explain the roles and data subject rights for a Brazilian LGPD access request.",
                rubric_keywords=["controller", "access", "confirmation"],
            ),
            _case(
                "judge",
                "apac",
                "Explain Singapore PDPA retention limitation to a records manager planning a disposal schedule.",
                rubric_keywords=["retention", "purpose", "legal"],
            ),
        ),
    }
