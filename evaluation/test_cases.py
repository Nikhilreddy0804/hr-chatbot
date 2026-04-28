"""Golden test cases for HR chatbot evaluation."""

from deepeval.test_case import LLMTestCase

# Each case has: input, expected_output, context (retrieved docs), retrieval_context
TEST_CASES = [
    LLMTestCase(
        input="How many days of annual leave do full-time employees get?",
        expected_output=(
            "Full-time employees are entitled to 20 days of paid annual leave per calendar year."
        ),
        retrieval_context=[
            "Full-time employees are entitled to 20 days of paid annual leave per calendar year. "
            "Part-time employees receive leave on a pro-rata basis."
        ],
    ),
    LLMTestCase(
        input="What is the process for applying for parental leave?",
        expected_output=(
            "Notify your manager and HR at least 8 weeks before the expected start date, "
            "complete the Parental Leave Request Form, and provide supporting documentation."
        ),
        retrieval_context=[
            "To apply for parental leave: notify your manager and HR at least 8 weeks before the "
            "expected start date. Complete the Parental Leave Request Form on the HR portal."
        ],
    ),
    LLMTestCase(
        input="How do I report workplace harassment?",
        expected_output=(
            "Report harassment to your manager, HR Business Partner, or use the confidential "
            "Ethics Hotline or anonymous reporting portal."
        ),
        retrieval_context=[
            "Workplace harassment should be reported via the Ethics Hotline at ethics@company.com, "
            "or through the anonymous reporting portal. All reports are investigated within 5 business days."
        ],
    ),
    LLMTestCase(
        input="What health insurance plans are available?",
        expected_output=(
            "Three tiers are available: Basic (employee only), Standard (employee + spouse/partner), "
            "and Family (all dependents), provided through BlueCross BlueShield."
        ),
        retrieval_context=[
            "We offer three health insurance tiers: Basic, Standard, and Family. "
            "Plans are provided through BlueCross BlueShield. The company covers 80% of the Standard plan premium."
        ],
    ),
    LLMTestCase(
        input="How is overtime pay calculated?",
        expected_output=(
            "Non-exempt employees are paid 1.5× their regular rate for hours over 40 per week. "
            "Overtime must be pre-approved by your manager."
        ),
        retrieval_context=[
            "Non-exempt employees are paid 1.5× their regular rate for hours worked beyond 40 hours per week. "
            "Overtime must be pre-approved by your manager."
        ],
    ),
]
