"""
Komputerowe Przetwarzanie Dokumentów I – rozwiązanie ćwiczeń
Uruchom:
    python rozwiazanie_kpd.py

Wymagana biblioteka:
    python -m pip install nltk

Skrypt pobiera potrzebne zasoby NLTK przy pierwszym uruchomieniu.
"""

import math
import random
import string
from collections import Counter

import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer


# ---------------------------------------------------------------------
# PART 0. GETTING STARTED
# ---------------------------------------------------------------------

# 0.1. IDE – przykłady i wyjaśnienie znajdują się w komentarzach poniżej.
# IDE (Integrated Development Environment) to program, który łączy
# edytor kodu, uruchamianie/debugowanie programu i narzędzia projektu.
# Przykłady: PyCharm, Visual Studio Code.

# 0.2. Biblioteka – gotowy zestaw funkcji/modułów do ponownego użycia.
# Przykłady bibliotek Python: math, random, nltk.

# 0.3. Importowanie bibliotek
print("\n=== 0.3 IMPORTS ===")
print("math.sqrt(25):", math.sqrt(25))
print("random.randint(1, 10):", random.randint(1, 10))
print('Counter(["cat", "dog", "cat"]):', Counter(["cat", "dog", "cat"]))
# import math udostępnia moduł pod nazwą math (np. math.sqrt()).
# from collections import Counter importuje bezpośrednio klasę Counter.

# 0.4. Instalacja NLTK:
# W terminalu: python -m pip install nltk

# 0.5. Pierwszy import NLTK
print("\n=== 0.5 NLTK ===")
print("NLTK version:", nltk.__version__)

# 0.6. Pobranie zasobów danych NLTK.
# punkt_tab jest potrzebny w nowszych wersjach NLTK do tokenizacji.
for resource in ("stopwords", "wordnet", "omw-1.4", "punkt", "punkt_tab"):
    nltk.download(resource, quiet=True)


# ---------------------------------------------------------------------
# PART 1. PYTHON FUNDAMENTALS FOR TEXT PROCESSING
# ---------------------------------------------------------------------

# 1.1. Character encoding: ASCII, Unicode and UTF-8
print("\n=== 1.1 CHARACTER ENCODING ===")
for character in ("A", "a", "7", "ą", "€"):
    print(f"ord({character!r}) =", ord(character))

print("chr(65) =", chr(65))
print('"Python".encode("utf-8") =', "Python".encode("utf-8"))
print('"żółć".encode("utf-8") =', "żółć".encode("utf-8"))
print('len("ą") =', len("ą"))
print('len("ą".encode("utf-8")) =', len("ą".encode("utf-8")))
# ASCII obejmuje 128 podstawowych znaków i nie zawiera np. ą, ę, ł ani €.
# Unicode przypisuje znakom punkty kodowe, a UTF-8 zapisuje je jako bajty.

# 1.2. Variables and data types
print("\n=== 1.2 VARIABLES AND DATA TYPES ===")
sample_string = "Natural language processing"
sample_integer = 42
sample_float = 3.14
sample_boolean = True

for variable in (sample_string, sample_integer, sample_float, sample_boolean):
    print(variable, "->", type(variable))

# 1.2. The string object
print("\n=== STRING OBJECT ===")
text = "Python is useful for natural language processing"
print("Text:", text)
print("Length:", len(text))
print("Character at index 0:", text[0])
print("Substring text[0:6]:", text[0:6])

# 1.3. String methods
print("\n=== 1.3 STRING METHODS ===")
example = "  Python Is Useful for Text Processing!  "
print("lower():", example.lower())
print("upper():", example.upper())
print("strip():", example.strip())
print("replace():", example.replace("Python", "NLTK"))
print("split():", example.split())
# lower() zmienia litery na małe; upper() na wielkie;
# strip() usuwa białe znaki z początku i końca;
# replace() zastępuje wskazany fragment; split() dzieli tekst na listę.

# 1.4. Lists and loops
print("\n=== 1.4 LISTS AND LOOPS ===")
words = ["language", "text", "computer", "Python", "analysis"]
for word in words:
    print(word)

# 1.5. Text files
print("\n=== 1.5 TEXT FILES ===")
file_name = "example.txt"
with open(file_name, "w", encoding="utf-8") as file:
    file.write("Hello, world! Zażółć gęślą jaźń.")

with open(file_name, "r", encoding="utf-8") as file:
    content = file.read()

print("Read from file:", content)


# ---------------------------------------------------------------------
# PART 2. BASIC TEXT PROCESSING WITH NLTK
# ---------------------------------------------------------------------

sample_sentence = "Natural language processing helps computers understand human language."
sample_paragraph = (
    "Dr Smith studies language processing. "
    "Does Python make text analysis easier? "
    "Yes, it provides useful tools!"
)

# 2.1. Word tokenization
print("\n=== 2.1 WORD TOKENIZATION ===")
tokens = word_tokenize(sample_sentence)
print(tokens)

# 2.2. Sentence tokenization
print("\n=== 2.2 SENTENCE TOKENIZATION ===")
sentences = sent_tokenize(sample_paragraph)
for sentence in sentences:
    print(sentence)

# 2.3. Count words
print("\n=== 2.3 COUNT WORDS ===")
tokens_with_punctuation = word_tokenize(sample_paragraph)
words_only = [
    token for token in tokens_with_punctuation
    if token not in string.punctuation
]
print("Tokens including punctuation:", len(tokens_with_punctuation))
print("Words excluding punctuation:", len(words_only))
print("Whitespace-separated items:", len(sample_paragraph.split()))

# 2.4. Count sentences
print("\n=== 2.4 COUNT SENTENCES ===")
sentence_test = "Python is useful. Do you use it? I use it every day!"
sentence_list = sent_tokenize(sentence_test)
print("Sentences:", sentence_list)
print("Number of sentences:", len(sentence_list))

# 2.5. Lowercase
print("\n=== 2.5 LOWERCASE ===")
mixed_case = "Python python PYTHON"
print("Original:", mixed_case)
print("Lowercase:", mixed_case.lower())
# Normalizacja wielkości liter sprawia, że Python, PYTHON i python
# są liczone jako to samo słowo.

# 2.6. Remove stop words
print("\n=== 2.6 REMOVE STOP WORDS ===")
stop_words = set(stopwords.words("english"))
stopword_input = "This is a simple example of text processing with Python."
stopword_tokens = word_tokenize(stopword_input.lower())
filtered_tokens = [
    token for token in stopword_tokens
    if token.isalpha() and token not in stop_words
]
print("Original tokens:", stopword_tokens)
print("After removing stop words and punctuation:", filtered_tokens)

# 2.8. Most common words
print("\n=== 2.8 MOST COMMON WORDS ===")
frequency_text = """
Python is useful for text analysis. Text analysis helps researchers study language.
Python provides tools for processing language, and language data can be analysed
with Python. Researchers use text processing to find common words in documents.
"""
frequency_tokens = [
    token for token in word_tokenize(frequency_text.lower())
    if token.isalpha() and token not in stop_words
]
counter_result = Counter(frequency_tokens)
freqdist_result = nltk.FreqDist(frequency_tokens)
print("Counter – 10 most common:", counter_result.most_common(10))
print("FreqDist – 10 most common:", freqdist_result.most_common(10))
# Dla tych samych tokenów Counter i FreqDist powinny zwrócić te same
# częstości i ranking (przy remisach kolejność może zależeć od kolejności danych).


# ---------------------------------------------------------------------
# PART 3. STEMMING AND LEMMATIZATION
# ---------------------------------------------------------------------

# 3.1. Stemming
print("\n=== 3.1 STEMMING ===")
stemmer = PorterStemmer()
related_words = ["connect", "connected", "connecting", "connection"]
for word in related_words:
    print(word, "->", stemmer.stem(word))

# 3.2. Stemming a text
print("\n=== 3.2 STEMMING A TEXT ===")
stemming_paragraph = (
    "The researchers are studying languages. "
    "They connected computers and were processing documents."
)
stemming_tokens = word_tokenize(stemming_paragraph.lower())
stemmed_tokens = [
    stemmer.stem(token) for token in stemming_tokens if token.isalpha()
]
print("Original words:", [t for t in stemming_tokens if t.isalpha()])
print("Stemmed words:", stemmed_tokens)
# Nie. Stemming może tworzyć formy, które nie są samodzielnymi słowami.

# 3.3. Lemmatization
print("\n=== 3.3 LEMMATIZATION ===")
lemmatizer = WordNetLemmatizer()
lemma_examples = ["cats", "running", "studies", "better", "went"]
for word in lemma_examples:
    print(
        word,
        "-> default:", lemmatizer.lemmatize(word),
        "| noun:", lemmatizer.lemmatize(word, pos="n"),
        "| verb:", lemmatizer.lemmatize(word, pos="v"),
        "| adjective:", lemmatizer.lemmatize(word, pos="a"),
    )
# Domyślna część mowy to rzeczownik. Podanie właściwego POS pozwala
# uzyskać trafniejszy lemat, np. went -> go przy pos="v".


# ---------------------------------------------------------------------
# PART 4. COMBINED PRACTICAL ASSIGNMENT
# ---------------------------------------------------------------------

print("\n=== PART 4 COMBINED PRACTICAL ASSIGNMENT ===")

combined_text = """
Python is a popular programming language.
Researchers use Python to analyse digital documents.
Text processing helps computers identify patterns in language.
The NLTK library provides tools for tokenization and linguistic analysis.
Students can count words, remove stop words, and examine frequent expressions.
Lemmatization reduces related word forms to their dictionary forms.
"""

# 1. Read text from a variable. Alternatively, read from a file:
# with open("input.txt", "r", encoding="utf-8") as file:
#     combined_text = file.read()

# 2. Convert to lowercase.
combined_lower = combined_text.lower()

# 3. Split into sentences and tokens.
combined_sentences = sent_tokenize(combined_lower)
combined_tokens = word_tokenize(combined_lower)

# 4. Remove punctuation.
combined_words = [token for token in combined_tokens if token.isalpha()]

# 5. Remove English stop words.
english_stop_words = set(stopwords.words("english"))
clean_words = [
    word for word in combined_words
    if word not in english_stop_words
]

# 6. Display number of sentences and remaining words.
print("Number of sentences:", len(combined_sentences))
print("Number of words after cleaning:", len(clean_words))
print("Cleaned words:", clean_words)

# 7. Display the 10 most common words.
print("10 most common words:", Counter(clean_words).most_common(10))

# 8. Apply stemming and lemmatization and compare with original words.
final_stems = [stemmer.stem(word) for word in clean_words]
final_lemmas = [lemmatizer.lemmatize(word, pos="v") for word in clean_words]

print("Original cleaned words:", clean_words)
print("Stemmed words:", final_stems)
print("Lemmatized words:", final_lemmas)

print("\nAll exercises completed.")
