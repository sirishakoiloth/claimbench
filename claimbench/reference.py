"""Reference data for the fictional Harbor Health Plan: procedure and diagnosis codes, and the rules.

Codes are real CPT/ICD-10-CM codes so the tasks look like real claims. The descriptions are
short plain-English labels written for this project, not official code descriptors.
"""

PROCEDURES = {
    "99203": ("New patient office visit", 165.00),
    "99213": ("Established patient office visit, low complexity", 110.00),
    "99214": ("Established patient office visit, moderate complexity", 165.00),
    "71046": ("Chest X-ray, 2 views", 95.00),
    "72148": ("MRI lumbar spine without contrast", 1150.00),
    "70450": ("CT head without contrast", 780.00),
    "74177": ("CT abdomen and pelvis with contrast", 1420.00),
    "93000": ("Electrocardiogram with interpretation", 60.00),
    "80053": ("Comprehensive metabolic panel", 48.00),
    "85025": ("Complete blood count", 32.00),
    "36415": ("Routine blood draw", 15.00),
    "97110": ("Therapeutic exercise, 15 minutes", 70.00),
    "90686": ("Flu vaccine", 40.00),
}

# Imaging that needs prior authorization under the plan policy (section 5.1).
PRIOR_AUTH_REQUIRED = {"72148", "70450", "74177"}

DIAGNOSES = {
    "J18.9": "Pneumonia, unspecified organism",
    "M54.50": "Low back pain, unspecified",
    "E11.9": "Type 2 diabetes without complications",
    "I10": "Essential hypertension",
    "Z00.00": "General adult exam without abnormal findings",
    "R07.9": "Chest pain, unspecified",
    "J06.9": "Acute upper respiratory infection",
    "R51.9": "Headache, unspecified",
    "K21.9": "Gastro-esophageal reflux disease",
    "R10.9": "Abdominal pain, unspecified",
}

# Clinically plausible pairings, so a lumbar MRI comes with back pain and not reflux.
VISIT_PATTERNS = [
    (["99213", "36415", "80053"], ["E11.9", "I10"]),
    (["99214", "71046"], ["J18.9", "R07.9"]),
    (["99213", "93000"], ["R07.9", "I10"]),
    (["99203", "85025", "36415"], ["Z00.00"]),
    (["99213", "90686"], ["J06.9"]),
    (["99214", "72148"], ["M54.50"]),
    (["99214", "70450"], ["R51.9"]),
    (["99214", "74177"], ["R10.9", "K21.9"]),
    (["97110", "97110"], ["M54.50"]),
]

TIMELY_FILING_DAYS = 90

# reason code -> (decision it forces, policy section)
REASONS = {
    "invalid_npi": ("deny", "2.1"),
    "provider_not_enrolled": ("deny", "2.2"),
    "member_not_eligible": ("deny", "3.1"),
    "timely_filing": ("deny", "4.1"),
    "missing_prior_auth": ("deny", "5.1"),
    "missing_diagnosis": ("pend", "6.1"),
    "total_mismatch": ("pend", "6.2"),
}


def decide(reasons: list[str]) -> str:
    """Section 7: any deny reason denies the claim; otherwise any pend reason pends it."""
    decisions = {REASONS[r][0] for r in reasons}
    return "deny" if "deny" in decisions else "pend" if "pend" in decisions else "approve"


POLICY_TEXT = """# Harbor Health Plan: claim adjudication policy (fictional)

## 2.1 Provider identification
Every claim must list the billing provider's 10-digit National Provider Identifier (NPI). The last digit is a
check digit computed with the Luhn algorithm over the prefix 80840 followed by the first nine digits. A claim
whose NPI fails the check digit is denied. Reason code: invalid_npi.

## 2.2 Network enrollment
The billing provider must be enrolled in the plan's provider registry. A claim from a provider with a valid
NPI that is not enrolled is denied. Reason code: provider_not_enrolled.

## 3.1 Member eligibility
The member must have active coverage on the date of service. Coverage is active from the coverage start date
through the coverage end date, inclusive. A claim for a date of service outside coverage is denied.
Reason code: member_not_eligible.

## 4.1 Timely filing
Claims must be received within 90 days of the date of service. The received date is the date stamped on the
claim by the mailroom. A claim received on day 91 or later is denied. Reason code: timely_filing.

## 5.1 Prior authorization
Advanced imaging requires a prior authorization number on the claim: CPT 72148 (lumbar MRI), 70450 (head CT),
and 74177 (abdomen and pelvis CT). A claim with any of these codes and no prior authorization number is
denied. Reason code: missing_prior_auth.

## 6.1 Diagnosis on every line
Every service line must point to a diagnosis code. A claim with a service line missing its diagnosis is
pended for correction. Reason code: missing_diagnosis.

## 6.2 Total charges
The total charge must equal the sum of the line charges. A claim whose total does not match is pended for
correction. Reason code: total_mismatch.

## 7 Decision
If any deny reason applies, the claim is denied. Otherwise, if any pend reason applies, it is pended.
Otherwise it is approved. List every reason that applies, not just the first one found.
"""


def policy_sections() -> dict[str, str]:
    sections, current, buf = {}, None, []
    for line in POLICY_TEXT.splitlines():
        if line.startswith("## "):
            if current:
                sections[current] = "\n".join(buf).strip()
            current, buf = line[3:].split(" ", 1)[0], [line[3:]]
        elif current:
            buf.append(line)
    if current:
        sections[current] = "\n".join(buf).strip()
    return sections
