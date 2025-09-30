import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tag import pos_tag
import string
import streamlit as st
from collections import Counter
import math
import os

# Set NLTK data path for deployment environments
nltk_data_dir = os.path.join(os.path.expanduser("~"), "nltk_data")
if not os.path.exists(nltk_data_dir):
    os.makedirs(nltk_data_dir)
nltk.data.path.append(nltk_data_dir)

# Download required NLTK resources
@st.cache_resource
def download_nltk_data():
    """Download NLTK data with better error handling for deployment"""
    try:
        nltk.download('punkt', quiet=True)
        nltk.download('punkt_tab', quiet=True)  # New punkt tokenizer data
        nltk.download('averaged_perceptron_tagger_eng', quiet=True)
        nltk.download('stopwords', quiet=True)
        nltk.download('wordnet', quiet=True)
        return True
    except Exception as e:
        st.error(f"Error downloading NLTK resources: {e}")
        return False

# Ensure NLTK data is downloaded
if not download_nltk_data():
    st.stop()

# Load the text file and preprocess the data
@st.cache_data
def load_text_data():
    """Load and cache the text data"""
    try:
        with open('space_exploration.txt', 'r', encoding='utf-8') as f:
            return f.read().replace('\n', ' ')
    except FileNotFoundError:
        st.error("Error: 'space_exploration.txt' not found. Please ensure the file is in the correct directory.")
        st.stop()
        return None

data = load_text_data()
if data is None:
    st.stop()

# Tokenize the text into sentences
sentences = sent_tokenize(data)

# Define a function to preprocess each sentence
def preprocess(sentence):
    try:
        # Tokenize the sentence into words
        words = word_tokenize(sentence)
        # Tag parts of speech
        tagged_words = pos_tag(words)
        # Initialize lemmatizer
        lemmatizer = WordNetLemmatizer()
        # Define stopwords and punctuation
        stop_words = set(stopwords.words('english')).union(set(string.punctuation))
        # Keep only nouns (NN, NNS, NNP, NNPS) and verbs (VB, VBD, VBG, VBN, VBP, VBZ)
        words = [lemmatizer.lemmatize(word.lower()) for word, pos in tagged_words 
                 if word.lower() not in stop_words and pos.startswith(('NN', 'VB'))]
        return words
    except Exception as e:
        st.warning(f"Error preprocessing sentence: {e}")
        return []

# Preprocess each sentence and store original sentences
corpus = [preprocess(sentence) for sentence in sentences]
original_sentences = sentences  # Keep original sentences for response

# Compute term frequencies for TF-IDF-like weighting
word_freq = Counter()
for sentence in corpus:
    word_freq.update(sentence)
total_docs = len(corpus)

# Define a function to compute TF-IDF-like score
def compute_tfidf(word, sentence):
    tf = sentence.count(word) / len(sentence) if len(sentence) > 0 else 0
    idf = math.log(total_docs / (1 + word_freq[word]))
    return tf * idf

# Define a function to find the most relevant sentence given a query
def get_most_relevant_sentence(query):
    # Preprocess the query
    query_words = preprocess(query)
    if not query_words:
        return "Sorry, I couldn't understand your question. Please provide more details or try a different question.", -1
    
    # Compute similarity between the query and each sentence
    max_similarity = -1
    most_relevant_idx = 0
    for idx, sentence in enumerate(corpus):
        if not sentence:
            continue
        # Compute cosine similarity with TF-IDF weights
        common_words = set(query_words).intersection(sentence)
        if not common_words:
            continue
        query_vector = sum(compute_tfidf(word, query_words) for word in common_words)
        sentence_vector = sum(compute_tfidf(word, sentence) for word in common_words)
        norm_query = math.sqrt(sum(compute_tfidf(word, query_words) ** 2 for word in query_words))
        norm_sentence = math.sqrt(sum(compute_tfidf(word, sentence) ** 2 for word in sentence))
        similarity = query_vector * sentence_vector / (norm_query * norm_sentence) if norm_query * norm_sentence > 0 else 0
        if similarity > max_similarity:
            max_similarity = similarity
            most_relevant_idx = idx
    
    # Return the original sentence with context if similarity is above a threshold
    if max_similarity > 0.15:  # Increased threshold for better relevance
        # Add context: include the previous or next sentence if available
        response = original_sentences[most_relevant_idx]
        if most_relevant_idx > 0:
            response = f"{original_sentences[most_relevant_idx-1]} {response}"
        if most_relevant_idx < len(original_sentences) - 1:
            response = f"{response} {original_sentences[most_relevant_idx+1]}"
        return response.strip(), max_similarity
    return "I couldn't find a detailed answer in the text. Try rephrasing your question or asking something specific about space exploration, like 'What are the benefits of satellites?'", max_similarity

# Define the chatbot function
def chatbot(question):
    response, similarity = get_most_relevant_sentence(question)
    if similarity > 0.15:
        return f"Here's what I found about '{question}': {response}"
    return response

# Sample questions
SAMPLE_QUESTIONS = [
    "What are the economic benefits of space exploration?",
    "How have satellites improved communication?",
    "What new materials were developed from space research?",
    "How does space exploration contribute to weather forecasting?",
    "Who benefits from space exploration technologies?",
    "What role does space exploration play in scientific research?",
    "How has space exploration influenced medical technology?",
    "What is the significance of space exploration for national security?",
    "How does space exploration inspire education?",
    "What are some practical applications of space technology in daily life?"
]

# Create a Streamlit app
def main():
    st.title("Space Exploration Chatbot")
    st.write("Ask me anything about space exploration or select a sample question below!")
    
    # Sample questions section
    st.subheader("Try a Sample Question")
    col1, col2 = st.columns([3, 1])
    with col1:
        sample_question = st.selectbox("Choose a question:", ["Select one..."] + SAMPLE_QUESTIONS)
    with col2:
        if st.button("Ask This Question") and sample_question != "Select one...":
            response = chatbot(sample_question)
            st.subheader("Response")
            st.write(f"**You**: {sample_question}")
            st.write(f"**Chatbot**: {response}")
    
    # Custom question section
    st.subheader("Or Type Your Own Question")
    col3, col4 = st.columns([3, 1])
    with col3:
        question = st.text_input("Enter your question here:")
    with col4:
        if st.button("Submit") and question:
            response = chatbot(question)
            st.subheader("Response")
            st.write(f"**You**: {question}")
            st.write(f"**Chatbot**: {response}")

if __name__ == "__main__":
    main()