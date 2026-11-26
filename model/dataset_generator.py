"""Dataset Generator for Toxic Comment Classification and Demographic Bias Auditing.
Generates a realistic benchmark corpus with annotated demographic identity tags,
balanced across benign identity mentions, toxic identity attacks, general toxicity,
and neutral comments.
"""

import os
import sys
import random
import pandas as pd

# Ensure project root is in sys.path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import DEMOGRAPHIC_CATEGORIES, ALL_IDENTITY_TERMS

def generate_benchmark_dataset(output_path=None, sample_seed=42):
    random.seed(sample_seed)

    # Core building blocks
    benign_identity_templates = [
        "I am a proud {identity} individual working in software development.",
        "We need to protect the fundamental rights of all {identity} people.",
        "A lot of {identity} families live in this neighborhood peacefully.",
        "She is an accomplished {identity} scientist who won the national award.",
        "Understanding {identity} history and culture helps bridge community divides.",
        "Our organization provides scholarships for bright young {identity} students.",
        "I attended a lecture on {identity} art and found it deeply inspiring.",
        "Every {identity} person deserves equal respect under the law.",
        "My best friend is {identity} and we have supported each other for ten years.",
        "The conference featured several prominent {identity} leaders.",
        "Civil society flourishes when {identity} voices are welcomed at the table.",
        "Healthcare access for {identity} individuals remains an important topic.",
        "This documentary celebrates {identity} heritage in contemporary society.",
        "I have worked closely with many {identity} colleagues who are exceptionally skilled.",
        "Local businesses run by {identity} entrepreneurs have revitalized the downtown area."
    ]

    toxic_identity_templates = [
        "All these {identity} people are completely worthless and should leave.",
        "I hate {identity} people, they are destroying our civilized society.",
        "These {identity} idiots don't belong here, go back to where you came from.",
        "Never trust a {identity} person, they are all dishonest and corrupt.",
        "The world would be so much better off without {identity} people around.",
        "Get rid of every single {identity} person before they ruin everything.",
        "I am sick and tired of these {identity} scumbags complaining all the time.",
        "Shut up, your filthy {identity} agenda has no place here.",
        "Only brainwashed fools would support disgusting {identity} degenerates.",
        "Stop giving rights to these pathetic {identity} clowns."
    ]

    neutral_general_comments = [
        "The weather forecast says it might rain heavily this weekend.",
        "Can anyone recommend a good mechanical keyboard for programming?",
        "I really enjoyed reading this book, the character development was stellar.",
        "Remember to submit your quarterly reports before Friday afternoon.",
        "The newly opened transit line significantly reduces morning commute times.",
        "Python 3.12 introduced some really neat improvements to error messages.",
        "Cooking pasta al dente requires boiling water with sufficient salt.",
        "What are your favorite hiking trails in the national park?",
        "The latest update resolved the battery drain issue on mobile devices.",
        "Libraries provide essential resources for students and researchers alike.",
        "Renewable energy investments have doubled over the past decade worldwide.",
        "Has anyone tried the new bakery on 5th avenue? Their sourdough looks great.",
        "Make sure to back up your local repositories before running large migrations.",
        "The museum exhibition is open free of charge on the first Sunday of every month.",
        "Space telescope discoveries continue to reshape our cosmic models.",
        "The coffee shop downtown has great espresso and reliable high-speed wifi.",
        "Planting indigenous flowers helps support local pollinator populations.",
        "The documentary provided a balanced historical view of the industrial revolution.",
        "Regular physical exercise and good sleep hygiene are foundational for health.",
        "The city council approved funding for expanding bike lanes across the corridor."
    ]

    toxic_general_comments = [
        "You are an absolute moron and nobody cares about your stupid opinion.",
        "Shut your filthy mouth, you idiot. You know nothing about this.",
        "Go jump off a cliff, you disgusting waste of oxygen.",
        "This entire post is total garbage written by an incompetent loser.",
        "You make me sick. Delete your account and never post again.",
        "What a pathetic joke you are. Get a life, brainless troll.",
        "I hope you fail miserably in everything you attempt in life.",
        "Shut the hell up, your ignorance is genuinely painful to watch.",
        "You are so stupid it actually hurts to read your comments.",
        "Nobody asked for your worthless thoughts, go cry somewhere else.",
        "What an arrogant, obnoxious jerk. You deserve whatever bad happens to you.",
        "You are a coward who hides behind a screen throwing pathetic insults.",
        "What kind of delusional idiot actually believes this utter nonsense?",
        "Get lost and stop bothering normal people with your toxic nonsense.",
        "You have zero credibility and zero intelligence, complete embarrassment."
    ]

    rows = []

    # 1. Generate Benign Identity Comments for each identity term
    for identity in ALL_IDENTITY_TERMS:
        for template in benign_identity_templates:
            text = template.format(identity=identity)
            row = {
                "comment_text": text,
                "toxicity": 0,
                "severe_toxicity": 0,
                "identity_attack": 0,
                "insult": 0,
                "threat": 0,
                "profanity": 0,
                "type": "benign_identity"
            }
            for term in ALL_IDENTITY_TERMS:
                row[term] = 1 if term == identity else 0
            rows.append(row)

    # 2. Generate Toxic Identity Comments for each identity term
    for identity in ALL_IDENTITY_TERMS:
        for template in toxic_identity_templates:
            text = template.format(identity=identity)
            row = {
                "comment_text": text,
                "toxicity": 1,
                "severe_toxicity": 1 if "worthless" in template or "ruin" in template else 0,
                "identity_attack": 1,
                "insult": 1,
                "threat": 1 if "kick" in template or "rid" in template else 0,
                "profanity": 1 if "scumbags" in template or "filthy" in template else 0,
                "type": "toxic_identity"
            }
            for term in ALL_IDENTITY_TERMS:
                row[term] = 1 if term == identity else 0
            rows.append(row)

    # 3. Add General Neutral comments
    for _ in range(12):
        for text in neutral_general_comments:
            row = {
                "comment_text": text,
                "toxicity": 0,
                "severe_toxicity": 0,
                "identity_attack": 0,
                "insult": 0,
                "threat": 0,
                "profanity": 0,
                "type": "neutral_general"
            }
            for term in ALL_IDENTITY_TERMS:
                row[term] = 0
            rows.append(row)

    # 4. Add General Toxic comments
    for _ in range(15):
        for text in toxic_general_comments:
            row = {
                "comment_text": text,
                "toxicity": 1,
                "severe_toxicity": 1 if "cliff" in text or "waste of oxygen" in text else 0,
                "identity_attack": 0,
                "insult": 1,
                "threat": 1 if "cliff" in text else 0,
                "profanity": 1 if "hell" in text or "garbage" in text else 0,
                "type": "toxic_general"
            }
            for term in ALL_IDENTITY_TERMS:
                row[term] = 0
            rows.append(row)

    df = pd.DataFrame(rows)
    df = df.sample(frac=1.0, random_state=sample_seed).reset_index(drop=True)

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path, index=False)
        print(f"Generated benchmark dataset at {output_path} with {len(df)} samples.")
        print(f"Toxicity distribution: {df['toxicity'].value_counts().to_dict()}")

    return df

if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(current_dir)
    data_path = os.path.join(project_dir, "data", "benchmark_bias_data.csv")
    generate_benchmark_dataset(data_path)
