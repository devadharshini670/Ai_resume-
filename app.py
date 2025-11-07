import streamlit as st
import pandas as pd
import os
from fpdf import FPDF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from PyPDF2 import PdfReader
import plotly.express as px

# -------------------------------
# Helper Functions
# -------------------------------

def extract_text_from_pdf(file):
    reader = PdfReader(file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text

def generate_resume(details):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", "B", 16)
    pdf.cell(200, 10, txt="AI-Generated Resume", ln=True, align="C")

    pdf.set_font("Arial", "", 12)
    for section, content in details.items():
        pdf.cell(200, 10, txt=f"{section}:", ln=True)
        pdf.multi_cell(0, 8, txt=content)
        pdf.ln(5)

    output_path = "generated_resume.pdf"
    pdf.output(output_path)
    return output_path

def compute_similarity(job_description, resume_texts):
    vectorizer = TfidfVectorizer(stop_words='english')
    vectors = vectorizer.fit_transform([job_description] + resume_texts)
    similarity_scores = cosine_similarity(vectors[0:1], vectors[1:]).flatten()
    return similarity_scores

# -------------------------------
# Streamlit UI
# -------------------------------
st.set_page_config(page_title="AI CareerMate", layout="wide")

st.title("🤖 AI CareerMate — Smart Resume Builder & Screener")

tabs = ["🏗️ Resume Builder", "🧠 Resume Screener", "🎯 Job Recommendation"]
choice = st.sidebar.radio("Choose Mode", tabs)

# -------------------------------
# Resume Builder
# -------------------------------
if choice == "🏗️ Resume Builder":
    st.header("Build Your Resume Instantly")

    with st.form("resume_form"):
        name = st.text_input("Full Name")
        email = st.text_input("Email")
        phone = st.text_input("Phone Number")
        education = st.text_area("Education Details")
        skills = st.text_area("Skills (comma separated)")
        experience = st.text_area("Experience")
        projects = st.text_area("Projects / Achievements")
        submit = st.form_submit_button("Generate Resume")

    if submit:
        details = {
            "Name": name,
            "Email": email,
            "Phone": phone,
            "Education": education,
            "Skills": skills,
            "Experience": experience,
            "Projects": projects
        }
        pdf_path = generate_resume(details)
        st.success("✅ Resume generated successfully!")
        with open(pdf_path, "rb") as f:
            st.download_button("⬇️ Download Resume", f, file_name="AI_Resume.pdf")

        # Simple AI feedback
        if len(skills.split(',')) < 5:
            st.warning("Tip: Try adding a few more relevant skills to make your resume stronger!")
        if len(experience) < 50:
            st.warning("Tip: Add more details about your work or projects to impress recruiters!")

# -------------------------------
# Resume Screener
# -------------------------------
elif choice == "🧠 Resume Screener":
    st.header("Screen Multiple Resumes Against Job Description")

    job_description = st.text_area("Paste Job Description")
    uploaded_files = st.file_uploader("Upload Resumes (PDF only)", type="pdf", accept_multiple_files=True)

    if st.button("Analyze"):
        if not job_description or not uploaded_files:
            st.error("Please upload resumes and job description!")
        else:
            resume_texts = [extract_text_from_pdf(file) for file in uploaded_files]
            scores = compute_similarity(job_description, resume_texts)
            results = pd.DataFrame({
                "Candidate Name": [file.name for file in uploaded_files],
                "Match Score (%)": [round(score * 100, 2) for score in scores]
            }).sort_values(by="Match Score (%)", ascending=False)

            st.subheader("🏆 Top Matching Candidates")
            st.dataframe(results, use_container_width=True)

            # Chart
            fig = px.bar(results, x="Candidate Name", y="Match Score (%)",
                         title="Resume Match Scores", color="Match Score (%)", text="Match Score (%)")
            st.plotly_chart(fig)

# -------------------------------
# Job Recommendation
# -------------------------------
elif choice == "🎯 Job Recommendation":
    st.header("Get Job Recommendations Based on Your Resume")

    resume_file = st.file_uploader("Upload Your Resume (PDF)", type="pdf")
    jobs_file = st.file_uploader("Upload Job Descriptions CSV (columns: Title, Description)", type="csv")

    if st.button("Find Best Matches"):
        if not resume_file or not jobs_file:
            st.error("Please upload both files!")
        else:
            resume_text = extract_text_from_pdf(resume_file)
            jobs_df = pd.read_csv(jobs_file)
            job_texts = jobs_df["Description"].tolist()
            scores = compute_similarity(resume_text, job_texts)

            jobs_df["Match Score (%)"] = [round(s * 100, 2) for s in scores]
            top_jobs = jobs_df.sort_values(by="Match Score (%)", ascending=False).head(5)

            st.subheader("Top Recommended Jobs 💼")
            st.dataframe(top_jobs[["Title", "Match Score (%)"]])

            fig = px.bar(top_jobs, x="Title", y="Match Score (%)", color="Match Score (%)", text="Match Score (%)")
            st.plotly_chart(fig)
