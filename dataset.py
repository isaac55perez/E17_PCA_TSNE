"""
Dataset module - Contains 110 sentences extracted from E16_KNN project.
Includes 90 training sentences (30 per category) and 20 test sentences.
Categories: S (Sports), I (Science & Innovation), A (Animals & Pets)
"""

import pandas as pd

# 30 Sports sentences
sentences_s = [
    "The team won the championship game.",
    "He scored a goal in the last minute.",
    "The olympics are held every four years.",
    "The quarterback threw a touchdown pass.",
    "The swimmer broke the world record.",
    "The basketball player dunked the ball.",
    "The tennis match lasted five hours.",
    "The soccer team advanced to the finals.",
    "The runner crossed the finish line.",
    "The coach gave a motivational speech.",
    "The players celebrated their victory.",
    "The referee made a controversial call.",
    "The athletes trained hard for the competition.",
    "The team lost the game by one point.",
    "The tournament attracted thousands of fans.",
    "The gymnast performed a difficult routine.",
    "The boxer knocked out his opponent.",
    "The golfer hit a hole in one.",
    "The skier won the downhill race.",
    "The volleyball team played an intense match.",
    "The cricket player hit a six.",
    "The rugby team scored a try.",
    "The baseball player hit a home run.",
    "The hockey team had a winning streak.",
    "The martial artist earned a black belt.",
    "The cyclist finished the race in first place.",
    "The weightlifter lifted a new personal record.",
    "The diver executed a perfect somersault.",
    "The badminton player won the championship.",
    "The table tennis team competed internationally.",
]

# 30 Science & Innovation sentences
sentences_i = [
    "The new discovery could revolutionize medicine.",
    "Scientists are working on a cure for the disease.",
    "The company is investing in research and development.",
    "The scientist discovered a new planet.",
    "The team developed a new software technology.",
    "The lab conducted groundbreaking experiments.",
    "Artificial intelligence is changing the world.",
    "The research project received funding from the government.",
    "The innovation team created a new product.",
    "Scientists found evidence of a new species.",
    "The university published a significant study.",
    "The technology company launched a new device.",
    "Renewable energy is becoming more popular.",
    "The geneticist made a breakthrough in DNA research.",
    "The astronomer observed a rare cosmic event.",
    "The pharmaceutical company developed a new drug.",
    "The physicist conducted a complex experiment.",
    "The biotechnology firm is advancing medical science.",
    "The mathematician solved a long-standing problem.",
    "The chemist discovered a novel compound.",
    "The engineer designed an innovative bridge.",
    "The computer scientist created a new algorithm.",
    "The microbiologist identified a new bacteria.",
    "The geologist discovered a rare mineral.",
    "The oceanographer explored deep-sea creatures.",
    "The nanotechnologist developed new materials.",
    "The climate scientist published research on global warming.",
    "The roboticist invented an advanced robot.",
    "The data scientist analyzed patterns in big data.",
    "The neurologist made discoveries about the brain.",
]

# 30 Animals & Pets sentences
sentences_a = [
    "The dog is a loyal and friendly companion.",
    "The cat is a popular choice for a pet.",
    "The veterinarian is trained to care for animals.",
    "My dog loves to chase squirrels.",
    "The bird sang a beautiful song.",
    "The elephant is the largest land animal.",
    "The lion is the king of the jungle.",
    "The fish swam in the aquarium.",
    "The rabbit hopped through the garden.",
    "The owl hunted at night.",
    "The horse ran across the field.",
    "The monkey swung from the trees.",
    "The penguin waddled on the ice.",
    "The parrot repeated what the owner said.",
    "The puppy played with a toy.",
    "The kitten pounced on a mouse.",
    "The whale migrated thousands of miles.",
    "The butterfly flew among the flowers.",
    "The ant worked in a colony.",
    "The bee collected pollen from flowers.",
    "The spider spun a web.",
    "The snake slithered through the grass.",
    "The deer grazed in the meadow.",
    "The squirrel gathered acorns for winter.",
    "The hedgehog curled into a ball.",
    "The hamster ran on its wheel.",
    "The guinea pig squeaked happily.",
    "The turtle moved slowly.",
    "The lizard basked in the sun.",
    "The crocodile lurked in the water.",
]

# 20 Test sentences (new sentences not in training set)
test_sentences = [
    ("The quarterback threw a touchdown pass.", "S"),
    ("The scientist discovered a new planet.", "I"),
    ("My dog loves to chase squirrels.", "A"),
    ("The basketball team won the championship.", "S"),
    ("Renewable energy is becoming more popular.", "I"),
    ("The cat is sleeping on the couch.", "A"),
    ("The swimmer broke the world record.", "S"),
    ("Artificial intelligence is changing the world.", "I"),
    ("The elephant is the largest land animal.", "A"),
    ("The tennis match was exciting and competitive.", "S"),
    ("Scientists published a breakthrough study.", "I"),
    ("The puppy played happily in the park.", "A"),
    ("The soccer team advanced to the finals.", "S"),
    ("The biotechnology firm is advancing medicine.", "I"),
    ("The bird sang a beautiful song.", "A"),
    ("The marathon runner crossed the finish line.", "S"),
    ("The mathematician solved a complex problem.", "I"),
    ("The veterinarian cared for the injured dog.", "A"),
    ("The golfer hit a hole in one.", "S"),
    ("The physicist conducted a fascinating experiment.", "I"),
]


def get_training_data():
    """
    Get training data (90 sentences with original group labels).
    Returns a pandas DataFrame with columns: 'sentence', 'group'
    """
    sentences = sentences_s + sentences_i + sentences_a
    groups = ["S"] * 30 + ["I"] * 30 + ["A"] * 30

    return pd.DataFrame({
        "sentence": sentences,
        "group": groups
    })


def get_test_data():
    """
    Get test data (20 new sentences with labels).
    Returns a pandas DataFrame with columns: 'sentence', 'group'
    """
    sentences = [s[0] for s in test_sentences]
    groups = [s[1] for s in test_sentences]

    return pd.DataFrame({
        "sentence": sentences,
        "group": groups
    })


def get_all_data():
    """
    Get all data (110 sentences: 90 training + 20 test).
    Returns a pandas DataFrame with columns: 'sentence', 'group'
    """
    train_df = get_training_data()
    test_df = get_test_data()

    return pd.concat([train_df, test_df], ignore_index=True)


if __name__ == "__main__":
    # Test the dataset
    train = get_training_data()
    test = get_test_data()
    all_data = get_all_data()

    print("Training data shape:", train.shape)
    print("Test data shape:", test.shape)
    print("All data shape:", all_data.shape)
    print("\nGroup distribution (all data):")
    print(all_data['group'].value_counts().sort_index())
