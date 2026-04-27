"""
Built-in labeled dataset (~25 sentences with per-word POS tags) and sample inputs
for the interactive transformer visualizer.

POS tag set (Universal Dependencies simplified):
  NOUN  - nouns (cat, river, bank)
  VERB  - verbs (runs, sat, is)
  ADJ   - adjectives (quick, brown, lazy)
  ADV   - adverbs (quickly, very, always)
  DET   - determiners (the, a, an, this)
  ADP   - adpositions / prepositions (in, on, by, over)
  PRON  - pronouns (she, he, they, it)
  CONJ  - conjunctions (and, or, but)
  NUM   - numerals (one, two, 42)
  PUNCT - punctuation (. , !)
  EOS   - end-of-sequence token (added automatically)
"""

# --- POS-labeled sentences for probing ---
LABELED_SENTENCES = [
    {
        "words": ["The", "cat", "sat", "on", "the", "mat"],
        "pos":   ["DET", "NOUN", "VERB", "ADP", "DET", "NOUN"],
    },
    {
        "words": ["She", "sells", "seashells", "by", "the", "seashore"],
        "pos":   ["PRON", "VERB", "NOUN", "ADP", "DET", "NOUN"],
    },
    {
        "words": ["The", "quick", "brown", "fox", "jumps", "over", "the", "lazy", "dog"],
        "pos":   ["DET", "ADJ", "ADJ", "NOUN", "VERB", "ADP", "DET", "ADJ", "NOUN"],
    },
    {
        "words": ["He", "runs", "very", "quickly", "every", "morning"],
        "pos":   ["PRON", "VERB", "ADV", "ADV", "DET", "NOUN"],
    },
    {
        "words": ["A", "large", "blue", "whale", "swims", "in", "the", "ocean"],
        "pos":   ["DET", "ADJ", "ADJ", "NOUN", "VERB", "ADP", "DET", "NOUN"],
    },
    {
        "words": ["They", "walked", "slowly", "through", "the", "dark", "forest"],
        "pos":   ["PRON", "VERB", "ADV", "ADP", "DET", "ADJ", "NOUN"],
    },
    {
        "words": ["The", "old", "man", "and", "the", "sea"],
        "pos":   ["DET", "ADJ", "NOUN", "CONJ", "DET", "NOUN"],
    },
    {
        "words": ["Dogs", "and", "cats", "are", "popular", "pets"],
        "pos":   ["NOUN", "CONJ", "NOUN", "VERB", "ADJ", "NOUN"],
    },
    {
        "words": ["She", "is", "a", "brilliant", "scientist"],
        "pos":   ["PRON", "VERB", "DET", "ADJ", "NOUN"],
    },
    {
        "words": ["Two", "birds", "sit", "on", "a", "tall", "branch"],
        "pos":   ["NUM", "NOUN", "VERB", "ADP", "DET", "ADJ", "NOUN"],
    },
    {
        "words": ["The", "river", "flows", "past", "the", "old", "bridge"],
        "pos":   ["DET", "NOUN", "VERB", "ADP", "DET", "ADJ", "NOUN"],
    },
    {
        "words": ["He", "carefully", "opened", "the", "heavy", "door"],
        "pos":   ["PRON", "ADV", "VERB", "DET", "ADJ", "NOUN"],
    },
    {
        "words": ["Three", "small", "mice", "ran", "across", "the", "floor"],
        "pos":   ["NUM", "ADJ", "NOUN", "VERB", "ADP", "DET", "NOUN"],
    },
    {
        "words": ["The", "teacher", "explained", "the", "difficult", "concept", "clearly"],
        "pos":   ["DET", "NOUN", "VERB", "DET", "ADJ", "NOUN", "ADV"],
    },
    {
        "words": ["Cats", "sleep", "for", "sixteen", "hours", "a", "day"],
        "pos":   ["NOUN", "VERB", "ADP", "NUM", "NOUN", "DET", "NOUN"],
    },
    {
        "words": ["She", "quietly", "read", "a", "long", "novel"],
        "pos":   ["PRON", "ADV", "VERB", "DET", "ADJ", "NOUN"],
    },
    {
        "words": ["The", "bright", "stars", "shine", "in", "the", "dark", "sky"],
        "pos":   ["DET", "ADJ", "NOUN", "VERB", "ADP", "DET", "ADJ", "NOUN"],
    },
    {
        "words": ["Birds", "fly", "south", "during", "the", "cold", "winter"],
        "pos":   ["NOUN", "VERB", "ADV", "ADP", "DET", "ADJ", "NOUN"],
    },
    {
        "words": ["The", "young", "girl", "smiled", "and", "waved"],
        "pos":   ["DET", "ADJ", "NOUN", "VERB", "CONJ", "VERB"],
    },
    {
        "words": ["Five", "children", "played", "in", "the", "sunny", "park"],
        "pos":   ["NUM", "NOUN", "VERB", "ADP", "DET", "ADJ", "NOUN"],
    },
    {
        "words": ["He", "is", "extremely", "clever", "but", "often", "lazy"],
        "pos":   ["PRON", "VERB", "ADV", "ADJ", "CONJ", "ADV", "ADJ"],
    },
    {
        "words": ["The", "red", "car", "stopped", "suddenly"],
        "pos":   ["DET", "ADJ", "NOUN", "VERB", "ADV"],
    },
    {
        "words": ["Scientists", "discovered", "a", "new", "planet"],
        "pos":   ["NOUN", "VERB", "DET", "ADJ", "NOUN"],
    },
    {
        "words": ["The", "nervous", "student", "answered", "every", "question", "correctly"],
        "pos":   ["DET", "ADJ", "NOUN", "VERB", "DET", "NOUN", "ADV"],
    },
    {
        "words": ["Wolves", "howl", "at", "the", "full", "moon"],
        "pos":   ["NOUN", "VERB", "ADP", "DET", "ADJ", "NOUN"],
    },
]

# All POS classes (sorted for consistency)
POS_CLASSES = sorted({"NOUN", "VERB", "ADJ", "ADV", "DET", "ADP", "PRON", "CONJ", "NUM", "EOS"})

# --- Sample demonstration inputs ---
SAMPLE_TEXTS = {
    "Polysemy (bank)": "The bank by the river bank",
    "Simple sentence": "The cat sat on the mat",
    "Complex sentence": "She carefully opened the heavy ancient door",
    "Numbers + nouns": "Three small mice ran across the floor",
}

SAMPLE_TIMESERIES = {
    "Sine wave":      [round(1.5 * __import__("math").sin(i * 0.5) + 2.0, 3) for i in range(12)],
    "Step function":  [0.5] * 4 + [2.5] * 4 + [1.0] * 4,
    "Random walk":    [0.0, 0.3, 0.7, 0.4, 0.9, 1.2, 0.8, 1.5, 1.1, 1.8, 2.0, 1.6],
    "Noisy trend":    [round(0.2 * i + 0.3 * ((-1)**i) + 0.1, 3) for i in range(12)],
}
