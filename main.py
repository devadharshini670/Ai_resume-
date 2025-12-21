import streamlit as st
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, HRFlowable
from reportlab.lib import colors
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from PyPDF2 import PdfReader
import re
import time
import nltk
from nltk.corpus import stopwords

# Download stopwords if not already
nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('english'))

# ---------------- DROPDOWN OPTIONS ----------------
JOB_ROLES = [
    "Select Role",
    "Python Developer",
    "Java Developer",
    "Full Stack Developer",
    "Data Scientist",
    "Machine Learning Engineer",
    "DevOps Engineer",
    "Frontend Developer",
    "Backend Developer",
    "Mobile App Developer",
    "Cloud Architect",
    "Cybersecurity Engineer",
    "Database Administrator",
    "UI/UX Designer",
    "Product Manager",
    "Business Analyst"
]

PROGRAMMING_LANGUAGES = [
    "Python", "Java", "JavaScript", "C++", "C", "C#", "Ruby", "Go", 
    "Rust", "Swift", "Kotlin", "PHP", "TypeScript", "R", "MATLAB", "Scala"
]

FRAMEWORKS_TOOLS = [
    "Django", "Flask", "React", "Angular", "Vue.js", "Node.js", "Spring Boot",
    "TensorFlow", "PyTorch", "Scikit-learn", "Pandas", "NumPy", "Docker", 
    "Kubernetes", "AWS", "Azure", "GCP", "Git", "Jenkins", "MongoDB", "PostgreSQL",
    "MySQL", "Redis", "Kafka", "Spark", "Hadoop"
]

SOFT_SKILLS = [
    "Problem Solving", "Team Collaboration", "Communication", "Leadership",
    "Critical Thinking", "Time Management", "Adaptability", "Creativity"
]

SPOKEN_LANGUAGES = [
    "English", "Hindi", "Tamil", "Telugu", "Kannada", "Malayalam", "Marathi",
    "Bengali", "Gujarati", "Punjabi", "Urdu", "Spanish", "French", "German", "Mandarin"
]

EXPERIENCE_LEVELS = [
    "Fresher (0-1 years)",
    "Entry Level (1-2 years)",
    "Mid Level (2-5 years)",
    "Senior Level (5-8 years)",
    "Expert Level (8+ years)",
    "No Experience"
]

# ---------------- PAGE SETUP ----------------
st.set_page_config(page_title="CareerBridge – AI Resume Builder & Screener", layout="wide")
st.markdown("<h1 style='text-align: center; color: #003366;'>CareerBridge</h1>", unsafe_allow_html=True)
st.markdown("<h4 style='text-align: center; color: gray;'>AI-Powered Resume Builder & Recruiter Screener</h4>", unsafe_allow_html=True)
st.markdown("---")

# ---------------- SMART TEXT GENERATORS ----------------
def expand_summary(role, skills):
    return (f"Results-driven {role} with a strong foundation in {skills}. "
            f"Dedicated to building innovative, scalable solutions that meet business objectives. "
            f"Committed to continuous learning and collaboration in cross-functional environments.")

def expand_experience(experience, role):
    return (f"As a {role}, {experience}. Contributed to developing efficient, reliable solutions "
            f"and ensured best practices were followed for clean, maintainable code.")

def expand_project_details(projects):
    lines = []
    for p in projects.split("\n"):
        p = p.strip()
        if not p:
            continue
        description = (
            f"<b>{p}</b><br/>"
            f"Designed and implemented this project with a focus on performance, usability, "
            f"and scalability. Collaborated with peers to apply agile methodologies "
            f"and ensure timely delivery of project goals."
        )
        lines.append(description)
    return "\n\n".join(lines)

def expand_objective(role):
    return (f"Seeking a position as a {role} where I can leverage my skills to contribute "
            f"to the organization's growth while developing expertise in emerging technologies.")

# ---------------- PDF GENERATOR ----------------
def generate_resume_pdf(data):
    file_path = "Professional_Resume.pdf"
    doc = SimpleDocTemplate(file_path, pagesize=A4, rightMargin=40, leftMargin=40, topMargin=50, bottomMargin=40)
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle("TitleStyle", parent=styles["Heading1"],
                                 fontSize=20, textColor=colors.HexColor("#003366"),
                                 alignment=1, spaceAfter=10, leading=22)

    header_style = ParagraphStyle("HeaderStyle", parent=styles["Normal"],
                                  fontSize=11, textColor=colors.black,
                                  alignment=1, spaceAfter=8)

    section_title = ParagraphStyle("SectionTitle", parent=styles["Heading2"],
                                   fontSize=13, textColor=colors.HexColor("#003366"),
                                   spaceBefore=10, spaceAfter=4)

    body_style = ParagraphStyle("BodyStyle", parent=styles["Normal"],
                                fontSize=11, leading=15, spaceAfter=6)

    content = []
    content.append(Paragraph(f"<b>{data['name']}</b>", title_style))
    contact_info = f"{data['email']} | {data['phone']}"
    content.append(Paragraph(contact_info, header_style))
    content.append(HRFlowable(width="100%", color=colors.gray, thickness=0.7,
                              spaceBefore=8, spaceAfter=10))

    def add_section(title, body):
        if body.strip():
            content.append(Paragraph(f"<b>{title}</b>", section_title))
            content.append(HRFlowable(width="100%", color=colors.lightgrey, thickness=0.3,
                                      spaceBefore=4, spaceAfter=4))
            for line in body.split("\n"):
                if line.strip():
                    content.append(Paragraph(line.strip(), body_style))
            content.append(Spacer(1, 8))

    add_section("PROFESSIONAL SUMMARY", data["summary"])
    add_section("EDUCATION", data["education"])
    add_section("PROJECTS", data["projects"])
    add_section("EXPERIENCE / INTERNSHIP", data["experience"])
    add_section("SKILLS", ", ".join([s.strip() for s in data["skills"].split(",")]))
    add_section("ACHIEVEMENTS", data["additional"])
    add_section("LANGUAGES", ", ".join([l.strip() for l in data["languages"].split(",")]))
    add_section("CAREER OBJECTIVE", data["objective"])

    def add_border(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(colors.lightgrey)
        canvas.setLineWidth(1)
        canvas.rect(20, 20, A4[0]-40, A4[1]-40)
        canvas.restoreState()

    doc.build(content, onFirstPage=add_border, onLaterPages=add_border)
    return file_path

# ---------------- IMPROVED TEXT CLEANING & ATS SCORING ----------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[\n\r•\-]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def extract_keywords_from_jd(job_description):
    """Extract important keywords from job description"""
    jd_clean = clean_text(job_description)
    
    # Common tech skills and tools
    tech_keywords = [
        'python', 'java', 'javascript', 'react', 'angular', 'node', 'django', 'flask',
        'machine learning', 'ml', 'ai', 'deep learning', 'data science', 'sql', 'nosql',
        'docker', 'kubernetes', 'aws', 'azure', 'gcp', 'git', 'agile', 'scrum',
        'rest api', 'microservices', 'devops', 'ci/cd', 'tensorflow', 'pytorch',
        'mongodb', 'postgresql', 'redis', 'kafka', 'spark', 'hadoop', 'excel'
    ]
    
    found_keywords = []
    for keyword in tech_keywords:
        if keyword in jd_clean:
            found_keywords.append(keyword)
    
    # Also extract words that appear frequently
    words = re.findall(r'\b[a-z]{3,}\b', jd_clean)
    word_freq = {}
    for word in words:
        if word not in stop_words:
            word_freq[word] = word_freq.get(word, 0) + 1
    
    # Add high-frequency words
    frequent_words = [w for w, count in word_freq.items() if count >= 2]
    found_keywords.extend(frequent_words[:15])
    
    return list(set(found_keywords))

def compute_enhanced_ats_score(resume_text, job_description):
    """
    Enhanced ATS scoring with multiple factors:
    1. Keyword matching (40%)
    2. Semantic similarity (40%)
    3. Resume completeness (20%)
    """
    resume_clean = clean_text(resume_text)
    job_clean = clean_text(job_description)
    
    # Extract keywords
    keywords = extract_keywords_from_jd(job_description)
    
    # 1. Keyword Match Score (40%)
    matches = 0
    matched_keywords = []
    for kw in keywords:
        if kw in resume_clean:
            matches += 1
            matched_keywords.append(kw)
    
    keyword_score = (matches / len(keywords)) if keywords else 0
    
    # 2. Semantic Similarity using TF-IDF (40%)
    try:
        vectorizer = TfidfVectorizer(
            lowercase=True, 
            stop_words='english', 
            ngram_range=(1, 2),
            max_features=500
        )
        vectors = vectorizer.fit_transform([job_clean, resume_clean])
        semantic_score = cosine_similarity(vectors[0:1], vectors[1:2]).flatten()[0]
    except:
        semantic_score = 0.3
    
    # 3. Resume Completeness Score (20%)
    completeness_factors = {
        'education': any(word in resume_clean for word in ['bachelor', 'master', 'degree', 'university', 'college', 'b.e', 'b.tech', 'm.tech']),
        'experience': any(word in resume_clean for word in ['experience', 'worked', 'developed', 'managed', 'led', 'internship']),
        'projects': any(word in resume_clean for word in ['project', 'built', 'created', 'designed', 'implemented']),
        'skills': len(re.findall(r'\bskills?\b', resume_clean)) > 0,
        'contact': any(word in resume_clean for word in ['email', 'phone', '@', 'contact'])
    }
    
    completeness_score = sum(completeness_factors.values()) / len(completeness_factors)
    
    # Weighted final score
    final_score = (0.40 * keyword_score + 
                   0.40 * semantic_score + 
                   0.20 * completeness_score)
    
    # Boost score slightly to avoid overly harsh scores
    final_score = min(1.0, final_score * 1.15)
    
    return final_score, matched_keywords

def get_match_category(score):
    """Categorize match quality"""
    if score >= 0.75:
        return "🟢 Excellent Match", "#28a745"
    elif score >= 0.60:
        return "🟡 Good Match", "#ffc107"
    elif score >= 0.45:
        return "🟠 Fair Match", "#fd7e14"
    else:
        return "🔴 Poor Match", "#dc3545"

# ---------------- CELEBRATION ANIMATION ----------------
def show_celebration():
    st.markdown("""
    <div style="position:relative; text-align:center; font-size:50px;">
        <div style="display:inline-block; animation: pop 0.8s ease-out 1;">🎉</div>
        <div style="position:absolute; top:-20px; left:20px; font-size:25px; animation: jump 1s ease-in-out;">•</div>
        <div style="position:absolute; top:-10px; right:20px; font-size:20px; animation: jump 1s ease-in-out 0.1s;">•</div>
        <div style="position:absolute; top:-25px; left:50%; font-size:15px; animation: jump 1s ease-in-out 0.2s;">•</div>
    </div>
    <style>
    @keyframes pop {0%{transform:scale(0);}50%{transform:scale(1.5);}100%{transform:scale(1);}}
    @keyframes jump {0%{transform:translateY(0);}50%{transform:translateY(-20px);}100%{transform:translateY(0);}}
    </style>
    """, unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
menu = ["🏗️ Build Resume", "🔍 Screen Resumes"]
choice = st.sidebar.radio("Choose Mode:", menu)

# ---------------- RESUME BUILDER ----------------
if choice == "🏗️ Build Resume":
    st.header("🧾 Build a Professional Resume")
    st.write("Provide your details below — an AI-optimized, ATS-friendly resume will be generated instantly.")

    with st.form("resume_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            name = st.text_input("Full Name*")
            email = st.text_input("Email*")
            phone = st.text_input("Phone Number*")
            role = st.selectbox("Role Applying For*", JOB_ROLES)
            experience_level = st.selectbox("Experience Level", EXPERIENCE_LEVELS)
        
        with col2:
            education = st.text_area("Education* (e.g., B.E CSE, XYZ College, 2024)")
            projects = st.text_area("Projects (each on a new line)")
            experience = st.text_area("Experience / Internship (short description)")
            additional = st.text_area("Achievements / Certifications")
        
        st.subheader("Skills Selection")
        col3, col4 = st.columns(2)
        
        with col3:
            st.write("**Programming Languages:**")
            selected_prog_langs = []
            for lang in PROGRAMMING_LANGUAGES[:8]:
                if st.checkbox(lang, key=f"prog_{lang}"):
                    selected_prog_langs.append(lang)
            
            st.write("**Frameworks & Tools:**")
            selected_frameworks = []
            for tool in FRAMEWORKS_TOOLS[:10]:
                if st.checkbox(tool, key=f"tool_{tool}"):
                    selected_frameworks.append(tool)
        
        with col4:
            st.write("**Additional Skills:**")
            for tool in FRAMEWORKS_TOOLS[10:20]:
                if st.checkbox(tool, key=f"tool2_{tool}"):
                    selected_frameworks.append(tool)
            
            st.write("**Soft Skills:**")
            selected_soft = []
            for skill in SOFT_SKILLS:
                if st.checkbox(skill, key=f"soft_{skill}"):
                    selected_soft.append(skill)
        
        st.subheader("Languages Known")
        selected_languages = st.multiselect(
            "Select Languages You Speak",
            SPOKEN_LANGUAGES,
            default=["English"]
        )
        
        submitted = st.form_submit_button("✨ Generate Resume")

    if submitted:
        if not name or role == "Select Role" or not email:
            st.warning("⚠️ Please fill at least your name, email, and select a role.")
        else:
            all_skills = selected_prog_langs + selected_frameworks + selected_soft
            skills_text = ", ".join(all_skills) if all_skills else "Problem Solving, Team Work"
            languages_text = ", ".join(selected_languages)
            
            with st.spinner("🎨 Building your professional resume..."):
                time.sleep(2)
                data = {
                    "name": name,
                    "email": email,
                    "phone": phone,
                    "summary": expand_summary(role, skills_text),
                    "education": education,
                    "projects": expand_project_details(projects),
                    "experience": expand_experience(experience, role),
                    "skills": skills_text,
                    "additional": additional,
                    "languages": languages_text,
                    "objective": expand_objective(role)
                }

                pdf_path = generate_resume_pdf(data)
                st.success("✅ Your professional resume is ready!")
                show_celebration()
                with open(pdf_path, "rb") as f:
                    st.download_button("⬇️ Download Resume (PDF)", f, file_name="Professional_Resume.pdf")

# ---------------- RESUME SCREENER ----------------
elif choice == "🔍 Screen Resumes":
    st.header("🔍 Intelligent Resume Screener")
    st.write("Upload resumes and provide a job description — AI will analyze and rank candidates with detailed insights.")

    job_description = st.text_area("Paste Job Description Here*", height=200, 
                                   placeholder="Enter the complete job description including required skills, experience, and qualifications...")
    uploaded_files = st.file_uploader("Upload Resume Files (.pdf or .txt)", 
                                     accept_multiple_files=True, 
                                     type=["pdf", "txt"])

    if st.button("🚀 Analyze Candidates", type="primary"):
        if job_description and uploaded_files:
            with st.spinner("🔍 Analyzing resumes with AI..."):
                time.sleep(2)
                resumes, names = [], []
                for f in uploaded_files:
                    file_name = f.name.rsplit(".", 1)[0]
                    names.append(file_name)
                    if f.name.endswith(".pdf"):
                        reader = PdfReader(f)
                        text = "".join(page.extract_text() or "" for page in reader.pages)
                    else:
                        text = f.read().decode("utf-8", errors="ignore")
                    resumes.append(text)

                results = []
                for name, resume_text in zip(names, resumes):
                    score, matched_keywords = compute_enhanced_ats_score(resume_text, job_description)
                    category, color = get_match_category(score)
                    results.append((name, score, category, color, matched_keywords))

                # Sort by score
                results.sort(key=lambda x: x[1], reverse=True)
                
                st.markdown("---")
                st.subheader("📊 Candidate Screening Results")
                st.write(f"**Total Candidates Analyzed:** {len(results)}")
                
                # Display results
                for i, (name, score, category, color, keywords) in enumerate(results, start=1):
                    with st.expander(f"**{i}. {name}** — Match Score: **{score*100:.1f}%** {category.split()[0]}", expanded=(i <= 3)):
                        col1, col2 = st.columns([2, 1])
                        
                        with col1:
                            st.markdown(f"### Match Quality: <span style='color:{color}'>{category}</span>", 
                                       unsafe_allow_html=True)
                            
                            # Score breakdown
                            st.progress(score)
                            
                            if score >= 0.60:
                                st.success(f"✅ **RECOMMENDED** - {name} is a strong candidate for this position!")
                                show_celebration()
                            elif score >= 0.45:
                                st.info(f"📋 **CONSIDER** - {name} shows potential with some skill gaps.")
                            else:
                                st.warning(f"⚠️ **NOT RECOMMENDED** - {name} may not be the best fit for this role.")
                        
                        with col2:
                            st.metric("Overall Score", f"{score*100:.1f}%")
                            
                            if score >= 0.75:
                                recommendation = "Strong Hire"
                            elif score >= 0.60:
                                recommendation = "Interview"
                            elif score >= 0.45:
                                recommendation = "Maybe"
                            else:
                                recommendation = "Pass"
                            
                            st.metric("Recommendation", recommendation)
                        
                        # Show matched keywords
                        if keywords:
                            st.write("**🎯 Matched Keywords:**")
                            keyword_tags = " ".join([f"`{kw}`" for kw in keywords[:10]])
                            st.markdown(keyword_tags)
                
                # Summary statistics
                st.markdown("---")
                st.subheader("📈 Summary Statistics")
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    excellent = sum(1 for r in results if r[1] >= 0.75)
                    st.metric("🟢 Excellent Matches", excellent)
                
                with col2:
                    good = sum(1 for r in results if 0.60 <= r[1] < 0.75)
                    st.metric("🟡 Good Matches", good)
                
                with col3:
                    fair = sum(1 for r in results if 0.45 <= r[1] < 0.60)
                    st.metric("🟠 Fair Matches", fair)
                
                with col4:
                    poor = sum(1 for r in results if r[1] < 0.45)
                    st.metric("🔴 Poor Matches", poor)
                
        else:
            st.warning("⚠️ Please upload at least one resume and provide a job description.")

