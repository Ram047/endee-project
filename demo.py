#!/usr/bin/env python3
"""
End-to-end demo: ingest sample documents, then run example queries.
Requires Endee running at localhost:8080.

Run:
    python scripts/demo.py
"""

import logging
import os
import sys

# Ensure project root is on path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.rag_engine import Document, RAGEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")

SAMPLE_DOCUMENTS = [
    Document(
        doc_id="acme-returns-policy",
        title="ACME Returns & Refund Policy",
        content="""
ACME Corp Return Policy (Effective January 2025)

Eligibility: Items may be returned within 30 days of delivery for a full refund. Items must be unused, in their original packaging, and accompanied by the order confirmation email.

Non-returnable items: Perishables, digital downloads, custom-engraved products, and items marked "Final Sale" cannot be returned.

Process: Initiate a return by logging into your account at acme.com/returns, selecting the order, and choosing "Start Return". A prepaid shipping label will be emailed within 2 business days.

Refund timeline: Once the returned item is received and inspected (up to 5 business days), the refund is issued to the original payment method. Credit cards typically see the credit within 3–7 business days; PayPal within 1–2 business days.

Exchanges: We do not offer direct exchanges. Please return the original item and place a new order.

Damaged items: If your item arrived damaged, contact support@acme.com within 48 hours with photos. We will ship a replacement at no charge or issue a full refund, at your choice.
        """,
        source="https://acme.com/returns-policy",
    ),
    Document(
        doc_id="acme-shipping-policy",
        title="ACME Shipping & Delivery Information",
        content="""
ACME Shipping Policy

Standard Shipping: 5–7 business days. Free on orders over $50; otherwise $5.99. Available in the contiguous United States only.

Expedited Shipping: 2–3 business days. $12.99 flat rate regardless of order size.

Overnight Shipping: Next business day delivery (order by 2 PM ET). $24.99 flat rate. Not available for items shipped from third-party warehouses.

International Shipping: Available to Canada, UK, Australia, and the EU. Rates are calculated at checkout and include estimated duties. Delivery takes 7–14 business days.

Order Tracking: A tracking number is emailed when your order ships. Use it at acme.com/track or on the carrier's website (UPS or FedEx depending on region).

Delays: During peak seasons (Black Friday, Christmas), delivery estimates may extend by 2–3 business days. ACME is not liable for carrier delays beyond our control.

Lost Packages: If your tracking shows delivered but you haven't received the package, contact support within 5 days. We will file a claim with the carrier and ship a replacement if the claim is confirmed.
        """,
        source="https://acme.com/shipping",
    ),
    Document(
        doc_id="acme-product-warranty",
        title="ACME Product Warranty",
        content="""
ACME Limited Warranty

Coverage: All ACME hardware products are warranted against defects in materials and workmanship for one (1) year from the date of original retail purchase.

What is covered: Manufacturing defects, component failures not caused by misuse, hardware malfunctions during normal use.

What is NOT covered: Damage from accidents, water, fire, or natural disasters; unauthorised modifications or repairs; cosmetic damage (scratches, dents); consumable parts (batteries, filters); damage from operating outside product specifications.

How to claim warranty: Contact warranty@acme.com with your order number, description of the defect, and photos. ACME will assess your claim within 3 business days and provide an RMA (Return Merchandise Authorization) number if approved.

Warranty service options: At ACME's discretion, we will repair, replace, or refund the product. Replacement units may be refurbished but will perform identically to new units.

Extended Warranty: ACME ProCare extends coverage to 3 years and includes accidental damage protection. Purchase within 30 days of product purchase at acme.com/procare. Cost: 15% of original product price.

Limitation of liability: ACME's total liability under this warranty is limited to the purchase price of the product. ACME is not liable for indirect, incidental, or consequential damages.
        """,
        source="https://acme.com/warranty",
    ),
]

DEMO_QUESTIONS = [
    "How do I return a damaged item?",
    "How long does standard shipping take and what does it cost?",
    "Is my laptop covered if I accidentally drop it in water?",
    "Can I exchange a product directly?",
    "How do I track my order?",
    "What is the extended warranty and how do I buy it?",
]


def main() -> None:
    print("\n" + "═" * 72)
    print("  RAG-ENDEE DEMO — Powered by Endee Vector Database")
    print("═" * 72 + "\n")

    engine = RAGEngine()

    # Ingest
    print("▶ Ingesting sample documents …")
    n = engine.ingest_documents(SAMPLE_DOCUMENTS)
    print(f"  ✓ {n} vectors stored in Endee index\n")

    # Run example queries
    for question in DEMO_QUESTIONS:
        response = engine.ask(question, top_k=3)
        print("─" * 72)
        print(f"Q: {response.question}")
        print(f"\nA: {response.answer}")
        if response.sources:
            srcs = ", ".join(s["title"] for s in response.sources)
            print(f"\n   Sources: {srcs}")
        print()

    print("═" * 72)
    print("  Demo complete. The Endee index persists — run more queries via CLI:")
    print('  python -m src.cli ask "Your question here"')
    print("═" * 72 + "\n")


if __name__ == "__main__":
    main()
