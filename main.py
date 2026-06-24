# Smart Resume Insights Analyzer
# Basic NLP-Based Resume Analysis

import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Sample Skill Database
SKILLS_DB = [
    "python", "java", "c++", "machine learning", "data science",
    "sql", "html", "css", "javascript", "nlp", "flask", "django"
]

# Sample Resume Text
resume_text = """
I am a Computer Science graduate with strong knowledge of Python,
Machine Learning, and Data Science. I have experience working with
SQL databases and Flask framework.
"""

# Sample Job Description
job_description = """
Looking for a candidate with skills in Python, Machine Learning,
Data Science, SQL, and Flask.
"""

# -----------------------------
# Text Preprocessing Function
# -----------------------------
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z ]', '', text)
    return text

# -----------------------------
# Skill Extraction Function
# -----------------------------
def extract_skills(text):
    extracted_skills = []
    for skill in SKILLS_DB:
        if skill in text:
            extracted_skills.append(skill)
    return extracted_skills

# -----------------------------
# Resume Matching Function
# -----------------------------
def calculate_match(resume, job_desc):
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform([resume, job_desc])
    similarity = cosine_similarity(vectors[0], vectors[1])
    return round(similarity[0][0] * 100, 2)

# -----------------------------
# Main Execution
# -----------------------------
resume_clean = preprocess_text(resume_text)
job_clean = preprocess_text(job_description)

skills_found = extract_skills(resume_clean)
match_percentage = calculate_match(resume_clean, job_clean)

print("SMART RESUME INSIGHTS ANALYZER")
print("-------------------------------")
print("Extracted Skills:", skills_found)
print("Resume Match Percentage:", match_percentage, "%")
