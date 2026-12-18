"""Company-brain sample for the cognee-first-impression tour.

77 one-chunk documents for a fictional company: 7 team directory entries, 10 vendor
register entries and 60 incident reports. Each tour question needs a chain of facts
across documents: incident -> service -> team -> lead or on-call engineer. The 53
incident reports that the questions do not ask about fill most of the 15 chunks
that plain RAG retrieves, so RAG often finds the incident but not the team entry.

The corpus is generated with a fixed seed, so every run ingests the same text.
"""

import random

TEAMS = {
    # team: (lead, on-call engineer, services)
    "Payments": ("Priya Raman", "Tomás Ortega", ["billing-api", "ledger-service"]),
    "Search": ("Aisha Bello", "Liam Novak", ["search-indexer", "query-gateway"]),
    "Identity": ("Marco Bianchi", "Sofia Lindqvist", ["auth-service", "sso-bridge"]),
    "Checkout": ("Hana Sato", "Yusuf Demir", ["cart-service", "payment-page"]),
    "Notifications": ("Diego Alvarez", "Mei Chen", ["email-sender", "push-relay"]),
    "Data Platform": ("Ingrid Holm", "Arjun Patel", ["event-pipeline", "metrics-store"]),
    "Mobile": ("Kwame Mensah", "Olivia Brooks", ["ios-backend", "android-backend"]),
}

VENDORS = {
    # vendor: (what it supplies, contract, contract manager, root cause it produces)
    "CertNova": (
        "TLS certificates",
        "C-2291",
        "Lena Fischer",
        "an expired TLS certificate issued by CertNova",
    ),
    "MailHarbor": (
        "transactional email delivery",
        "C-3107",
        "Lena Fischer",
        "a MailHarbor delivery queue backlog",
    ),
    "Skyline DNS": ("managed DNS", "C-1844", "Lena Fischer", "a Skyline DNS resolution failure"),
    "CloudCrate": ("object storage", "C-2560", "Jonas Weber", "a CloudCrate storage region outage"),
    "PagerPoint": ("alert routing", "C-1990", "Jonas Weber", "a PagerPoint webhook failure"),
    "GeoLoc": ("IP geolocation", "C-3301", "Ruth Okafor", "GeoLoc API rate limiting"),
    "StreamForge": (
        "managed message queues",
        "C-2718",
        "Ruth Okafor",
        "a StreamForge broker failover",
    ),
    "Payvia": ("card payment processing", "C-1402", "Ruth Okafor", "a Payvia processor timeout"),
    "SMSly": ("SMS delivery", "C-3550", "Tom Brennan", "an SMSly carrier gateway outage"),
    "Fontaine CDN": (
        "content delivery",
        "C-2044",
        "Tom Brennan",
        "a Fontaine CDN cache purge failure",
    ),
}

# Incidents caused by Lena Fischer's vendors: (date, service, vendor, minutes).
# The other 53 incidents are generated from the remaining vendors.
KEY_INCIDENTS = [
    ("14 March 2026", "billing-api", "CertNova", 47),
    ("2 May 2026", "auth-service", "CertNova", 31),
    ("9 February 2026", "email-sender", "MailHarbor", 88),
    ("21 June 2026", "email-sender", "MailHarbor", 52),
    ("11 April 2026", "query-gateway", "Skyline DNS", 26),
    ("3 August 2026", "cart-service", "Skyline DNS", 64),
    ("19 September 2026", "push-relay", "Skyline DNS", 19),
]

FIXES = [
    "The fix was a manual failover.",
    "The fix was to retry the failed requests after the vendor recovered.",
    "The fix was a configuration rollback.",
    "Engineers added a temporary workaround and opened a follow-up ticket.",
]
MONTHS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
]


def build_documents():
    """Return the 77 sample documents as strings, the same on every call."""
    rng = random.Random(7)
    docs = []
    for team, (lead, oncall, services) in TEAMS.items():
        docs.append(
            f"Team directory: the {team} team. {lead} leads the {team} team. "
            f"The {team} team owns the {services[0]} and {services[1]} services. "
            f"{oncall} is the {team} on-call engineer in 2026."
        )
    for vendor, (supplies, contract, manager, _) in VENDORS.items():
        docs.append(
            f"Vendor register: {vendor}. {vendor} supplies {supplies} under contract "
            f"{contract}. {manager} in Procurement manages the {vendor} contract."
        )
    incidents = list(KEY_INCIDENTS)
    other_vendors = [v for v, d in VENDORS.items() if d[2] != "Lena Fischer"]
    all_services = [s for _, _, services in TEAMS.values() for s in services]
    for _ in range(53):
        incidents.append(
            (
                f"{rng.randint(1, 28)} {rng.choice(MONTHS)} {rng.choice([2025, 2026])}",
                rng.choice(all_services),
                rng.choice(other_vendors),
                rng.randint(5, 120),
            )
        )
    rng.shuffle(incidents)
    for n, (date, service, vendor, minutes) in enumerate(incidents, start=1):
        docs.append(
            f"Incident report INC-{n:03d}. On {date} the {service} service was down for "
            f"{minutes} minutes. The root cause was {VENDORS[vendor][3]}. {rng.choice(FIXES)}"
        )
    return docs


DOCS = build_documents()

# Tour questions with the results observed on cognee 1.6.11 (default search routing,
# fresh session per call, three runs each). "cognee" and "rag" are the expected answers.
QUESTIONS = [
    {
        "question": "Who leads the team whose service went down because of the "
        "Skyline DNS failure in August 2026?",
        "cognee": "Hana Sato, who leads the Checkout team that owns cart-service.",
        "rag": "Finds cart-service, but says the context does not name the team lead.",
        "verdict": "better",
    },
    {
        "question": "Who was the on-call engineer for the team whose service went down "
        "because of the CertNova certificate problem on 2 May 2026?",
        "cognee": "Sofia Lindqvist, the Identity team's on-call engineer.",
        "rag": "Finds the auth-service outage, but says the context does not name the "
        "on-call engineer.",
        "verdict": "better",
    },
    {
        "question": "Who leads the team responsible for the service that went down for "
        "47 minutes because of an expired CertNova certificate?",
        "cognee": "Priya Raman, who leads the Payments team that owns billing-api.",
        "rag": "Finds billing-api, but says the context does not name the team lead.",
        "verdict": "better",
    },
    {
        "question": "Which team owned the service that MailHarbor took down on "
        "9 February 2026, and who leads it?",
        "cognee": "The Notifications team, which owns email-sender, led by Diego Alvarez.",
        "rag": "The same answer.",
        "verdict": "same",
    },
    {
        "question": "Who manages the contract of the vendor that caused the 64-minute "
        "cart-service outage?",
        "cognee": "Names Skyline as the cause, but says the context does not name who "
        "manages its contract.",
        "rag": "Lena Fischer, who manages the Skyline DNS contract.",
        "verdict": "worse",
    },
]
