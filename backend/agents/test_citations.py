
from maintenance_agent import CitationValidator


evidence = {
    "T1": {
        "file_name": "grundfos_cr_manual.pdf",
        "page": "13",
        "type": "text",
    },
    "I1": {
        "file_name": "grundfos_cr_manual",
        "page": "16",
        "type": "image",
    },
}

validator = CitationValidator(evidence)

test_cases = [
    {
        "name": "Valid citation",
        "payload": {
            "claims": [
                {
                    "statement": "The manual includes pump mounting instructions.",
                    "evidence_ids": ["T1"],
                }
            ]
        },
        "expected": True,
    },
    {
        "name": "Invented source",
        "payload": {
            "claims": [
                {
                    "statement": "The pump requires mounting bolts.",
                    "evidence_ids": ["T99"],
                }
            ]
        },
        "expected": False,
    },
    {
        "name": "Invented figure",
        "payload": {
            "claims": [
                {
                    "statement": "Fig. 46 shows the installation.",
                    "evidence_ids": ["I1"],
                }
            ]
        },
        "expected": False,
    },
    {
        "name": "Model-written page reference",
        "payload": {
            "claims": [
                {
                    "statement": "See page 99 for installation.",
                    "evidence_ids": ["T1"],
                }
            ]
        },
        "expected": False,
    },
    {
        "name": "Missing citation",
        "payload": {
            "claims": [
                {
                    "statement": "The pump must be inspected.",
                    "evidence_ids": [],
                }
            ]
        },
        "expected": False,
    },
]

for test in test_cases:

    claims, errors = validator.validate(
        test["payload"]
    )

    accepted = bool(claims) and not errors

    assert accepted == test["expected"], (
        f"FAILED: {test['name']}"
    )

    print(
        f"PASS: {test['name']} "
        f"(accepted={accepted})"
    )

print("\nAll citation validation tests passed.")
