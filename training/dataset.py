"""Prepare the HR instruction-tuning dataset for QLoRA fine-tuning."""

import json
from pathlib import Path
from datasets import Dataset

HR_SYSTEM = (
    "You are an expert HR assistant. Answer employee questions accurately and professionally "
    "based on company policies and HR best practices."
)

# Seed dataset — extend or replace with your own JSONL file
SEED_DATA = [
    {
        "instruction": "How many days of annual leave am I entitled to?",
        "response": (
            "Full-time employees are entitled to 20 days of paid annual leave per calendar year. "
            "Part-time employees receive leave on a pro-rata basis. Leave accrues from your first day "
            "of employment and up to 5 days can be carried over to the next year with manager approval."
        ),
    },
    {
        "instruction": "What is the process for applying for parental leave?",
        "response": (
            "To apply for parental leave: (1) Notify your manager and HR at least 8 weeks before "
            "the expected start date. (2) Complete the Parental Leave Request Form on the HR portal. "
            "(3) Provide supporting documentation (birth certificate, adoption order). "
            "Eligible employees receive 16 weeks of fully paid primary caregiver leave and "
            "4 weeks for secondary caregivers."
        ),
    },
    {
        "instruction": "What is the company's remote work policy?",
        "response": (
            "Employees may work remotely up to 3 days per week with manager approval. "
            "Core collaboration hours are 10 AM – 3 PM local time. Remote workers must maintain "
            "a secure, distraction-free workspace and use company-approved VPN for all work activities. "
            "Equipment is provided for roles designated as remote-eligible."
        ),
    },
    {
        "instruction": "How do I report a workplace harassment incident?",
        "response": (
            "Workplace harassment should be reported immediately through one of these channels: "
            "(1) Speak directly to your manager or HR Business Partner. "
            "(2) Submit a confidential report via the Ethics Hotline at ethics@company.com. "
            "(3) Use the anonymous reporting portal on the HR intranet. "
            "All reports are investigated within 5 business days. Retaliation against reporters is "
            "strictly prohibited and is itself a disciplinary offense."
        ),
    },
    {
        "instruction": "What are the health insurance options available to employees?",
        "response": (
            "We offer three health insurance tiers: Basic (employee only), Standard (employee + spouse/partner), "
            "and Family (all dependents). Plans are provided through BlueCross BlueShield. "
            "The company covers 80% of the premium for the Standard plan. Enrollment is open during "
            "your first 30 days and annually in November. Contact benefits@company.com for plan details."
        ),
    },
    {
        "instruction": "What is the performance review cycle?",
        "response": (
            "Performance reviews occur twice a year: mid-year in June and annual in December. "
            "The process: (1) Self-assessment submitted by the employee. "
            "(2) Manager review and rating (1–5 scale). "
            "(3) Calibration with HR and senior leadership. "
            "(4) One-on-one feedback meeting. "
            "Ratings directly influence merit increases and bonus eligibility."
        ),
    },
    {
        "instruction": "How do I update my emergency contact information?",
        "response": (
            "Emergency contact information can be updated anytime through the HR Self-Service portal "
            "at hrportal.company.com under Profile → Emergency Contacts. "
            "Changes take effect immediately. Please ensure your information is current, especially "
            "after major life events such as marriage, divorce, or relocation."
        ),
    },
    {
        "instruction": "What is the disciplinary procedure for policy violations?",
        "response": (
            "The company follows a progressive disciplinary approach: "
            "(1) Verbal warning documented in HR file. "
            "(2) Written warning with improvement plan. "
            "(3) Final written warning with performance improvement plan (PIP). "
            "(4) Termination. "
            "Serious misconduct (fraud, harassment, violence) may result in immediate dismissal "
            "without prior warnings. All disciplinary actions are reviewed by HR before issuance."
        ),
    },
    {
        "instruction": "What training and development opportunities are available?",
        "response": (
            "Employees have access to: (1) LinkedIn Learning — unlimited license provided. "
            "(2) Annual learning budget of $1,500 for external courses, certifications, or conferences. "
            "(3) Internal mentorship program — apply via HR portal. "
            "(4) Leadership development cohorts for high-potential employees (nominated annually). "
            "Requests for external training require manager approval and a completed Training Request Form."
        ),
    },
    {
        "instruction": "How is overtime calculated and paid?",
        "response": (
            "Non-exempt (hourly) employees are paid 1.5× their regular rate for hours worked beyond "
            "40 hours per week. Overtime must be pre-approved by your manager. "
            "Exempt (salaried) employees are not eligible for overtime pay but may be granted "
            "compensatory time off at manager discretion. Overtime pay is included in the next "
            "regular paycheck cycle."
        ),
    },
]


def format_sample(sample: dict) -> dict:
    """Format a sample into the chat template format."""
    messages = [
        {"role": "system", "content": HR_SYSTEM},
        {"role": "user", "content": sample["instruction"]},
        {"role": "assistant", "content": sample["response"]},
    ]
    return {"messages": messages, "text": _to_text(messages)}


def _to_text(messages: list[dict]) -> str:
    parts = []
    for m in messages:
        parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>")
    parts.append("<|im_start|>assistant\n")
    return "\n".join(parts)


def load_jsonl(path: str) -> list[dict]:
    data = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def build_dataset(extra_jsonl: str = None) -> Dataset:
    data = list(SEED_DATA)
    if extra_jsonl and Path(extra_jsonl).exists():
        data.extend(load_jsonl(extra_jsonl))

    formatted = [format_sample(s) for s in data]
    return Dataset.from_list(formatted)


def save_seed_jsonl(output_path: str = "training/data/hr_dataset.jsonl"):
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for sample in SEED_DATA:
            f.write(json.dumps(sample) + "\n")
    print(f"Saved {len(SEED_DATA)} samples to {output_path}")


if __name__ == "__main__":
    save_seed_jsonl()
    ds = build_dataset()
    print(f"Dataset size: {len(ds)}")
    print(ds[0]["text"][:500])
