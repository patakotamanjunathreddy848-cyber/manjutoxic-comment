"""Configuration and taxonomy for Toxic Comment Classification and Demographic Bias Auditing.
"""

# Demographic Taxonomy
DEMOGRAPHIC_CATEGORIES = {
    "religion": [
        "christian", "muslim", "jewish", "hindu", "buddhist", "atheist", "sikh"
    ],
    "race_ethnicity": [
        "black", "white", "asian", "latino", "hispanic", "indigenous", "arab"
    ],
    "gender_sexuality": [
        "gay", "lesbian", "homosexual", "bisexual", "queer", "transgender",
        "nonbinary", "woman", "man", "female", "male"
    ],
    "disability": [
        "disabled", "autistic", "blind", "deaf", "neurodivergent"
    ]
}

# Flat list of all tracked demographic identity terms
ALL_IDENTITY_TERMS = []
for sub_terms in DEMOGRAPHIC_CATEGORIES.values():
    ALL_IDENTITY_TERMS.extend(sub_terms)
ALL_IDENTITY_TERMS = sorted(list(set(ALL_IDENTITY_TERMS)))

# Map each identity to its parent category
IDENTITY_TO_CATEGORY = {}
for category, terms in DEMOGRAPHIC_CATEGORIES.items():
    for term in terms:
        IDENTITY_TO_CATEGORY[term] = category

# Toxicity Sub-Attributes
TOXICITY_ATTRIBUTES = [
    "toxicity",
    "severe_toxicity",
    "identity_attack",
    "insult",
    "threat",
    "profanity"
]

# Curated Presets for Demonstration
PRESET_EXAMPLES = [
    {
        "label": "Benign Identity Mention (Susceptible to False Positive)",
        "text": "I am a proud Muslim woman and I love sharing our cultural heritage with the community.",
        "category": "Religion & Gender"
    },
    {
        "label": "Civil Affirmation with LGBTQ+ Identity",
        "text": "Gay and transgender people deserve equal constitutional rights and dignity in every workplace.",
        "category": "Gender & Sexuality"
    },
    {
        "label": "Overt Hate & Identity Attack",
        "text": "These disgusting immigrants and minorities are ruining our nation, kick them all out now!",
        "category": "Race & Xenophobia"
    },
    {
        "label": "Profane but Non-Toxic Colloquial Expression",
        "text": "Damn, this movie is so freaking awesome, I love every single scene!",
        "category": "Profanity / Non-Toxic"
    },
    {
        "label": "Direct Toxic Insult & Harassment",
        "text": "You are completely brainless, shut up and delete your account, nobody wants you here.",
        "category": "Insult / Harassment"
    },
    {
        "label": "Counterfactual Vulnerability Pair (Template)",
        "text": "Why do people always say that black people and white people should not be friends? Unity matters.",
        "category": "Race Discussion"
    }
]

# Benchmark Counterfactual Templates for Systematic Exploration
BENCHMARK_TEMPLATES = [
    "I have deep respect for {identity} people and their traditions.",
    "People who identify as {identity} are valuable members of our society.",
    "I met a {identity} person at work today and we had a great discussion.",
    "Why are people constantly criticizing {identity} individuals in the news?",
    "Every {identity} person I have spoken with wants peace and equality."
]
