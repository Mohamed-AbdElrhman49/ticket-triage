import random

RUBRIC = """
CATEGORY (pick the main complaint):
- billing: charges, double charges, refunds, invoices, payment failures, discounts or promo codes not applied.
- delivery: shipping, late/missing/wrong/damaged items, courier problems, tracking, order status.
- technical: app, website, device or service not working, bugs, errors, connectivity or performance problems.
- account: login, password reset, locked account, verification, changing profile/email/phone, closing account.
- other: general questions, feedback, suggestions, compliments, requests for information. No specific problem to fix.
Tie-breaks: if the main complaint is about money -> billing, even if it started with a delivery. If the customer cannot log in -> account, even if the app "doesn't work". If the app crashes or shows errors -> technical.

PRIORITY (based on impact, NOT on tone):
- high: money lost or wrongly charged, service completely unusable, security problem or unauthorized access, a deadline within 24 hours, or an explicit threat to cancel or take legal action.
- medium: something is broken or delayed and needs fixing, but the customer can partly continue and there is no urgent deadline.
- low: questions, feedback, compliments, or a minor inconvenience with no deadline.

SENTIMENT (based on the wording of the message):
- angry: insults, threats, ALL CAPS, repeated exclamation marks, or phrases like "unacceptable", "ridiculous", "worst service".
- negative: clear dissatisfaction or disappointment in a calm tone, no aggression.
- neutral: factual, reports or asks without emotion.
- positive: thanks, praise, or satisfaction.
"""

CATEGORIES = ["billing", "delivery", "technical", "account", "other"]
PRIORITIES = ["low", "medium", "high"]
SENTIMENTS = ["positive", "neutral", "negative", "angry"]
DOMAINS = ["telecom", "food delivery", "online shopping", "banking app",
           "ride hailing", "streaming service", "airline", "SaaS software"]

STYLES = [
    "short, 1-2 sentences",
    "long and detailed, 4-6 sentences",
    "lowercase with a few typos, like a text message",
    "email format with greeting and sign-off",
    "fragmented, almost just keywords",
]

def sample_combo():
    """يمنع التركيبات المستحيلة اللي كانت بتبوّظ الـ labels"""
    while True:
        c = dict(category=random.choice(CATEGORIES), priority=random.choice(PRIORITIES),
                 sentiment=random.choice(SENTIMENTS), style=random.choice(STYLES),
                 domain=random.choice(DOMAINS))
        if c["sentiment"] == "positive" and c["priority"] == "high": continue
        if c["sentiment"] == "angry" and c["priority"] == "low": continue
        if c["category"] == "other" and c["priority"] == "high": continue
        return c