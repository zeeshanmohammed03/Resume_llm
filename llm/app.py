# app.py
import streamlit as st
import google.generativeai as genai  # Replaced transformers
from sklearn.metrics.pairwise import cosine_similarity  # Replaced sentence_transformers.util
import numpy as np
import PyPDF2
import nltk
import re
import io
import os
from sklearn.preprocessing import minmax_scale
nltk.download('punkt', quiet=True)

st.set_page_config(page_title="AI Resume & Interview Assistant", layout="wide", page_icon="💼")

# ---------- Helper utilities ----------

@st.cache_resource(show_spinner="Loading AI models...")
def load_models():
    """
    Loads the Gemini models using the API key from Streamlit secrets.
    """
    try:
        # Configure the generative AI SDK with the API key
        genai.configure(api_key=st.secrets["GOOGLE_API_KEY"])
    except Exception as e:
        st.error(f"Failed to configure Gemini API. Make sure you have a GOOGLE_API_KEY in your st.secrets: {e}")
        return None, None
    
    # Load the generative model (Flash for speed)
    gen_model = genai.GenerativeModel('gemini-1.5-flash-latest')

    
    # Define the embedding model name (used by the embedding API)
    embed_model_name = 'text-embedding-004'

    
    return gen_model, embed_model_name

# Load models at startup
gen_model, embed_model_name = load_models()

# Stop the app if models failed to load (e.g., bad API key)
if not gen_model or not embed_model_name:
    st.error("Models failed to load. Please check your GOOGLE_API_KEY in .streamlit/secrets.toml and restart.")
    st.stop()


SAMPLE_SKILLS = [
    # common skills — you can expand this list
    "python","java","c++","sql","mongodb","tensorflow","pytorch","keras","scikit-learn",
    "nlp","computer vision","git","docker","kubernetes","aws","azure","gcp","react","node.js","javascript",
    "html","css","rest api","linux","shell","excel","tableau","power bi","data analysis","machine learning",
    "deep learning","probability","statistics","regression","classification","clustering","ci/cd"
]

def read_pdf(file_bytes):
    try:
        pdf = PyPDF2.PdfReader(io.BytesIO(file_bytes))
        text = []
        for p in pdf.pages:
            try:
                text.append(p.extract_text() or "")
            except:
                text.append("")
        return "\n".join(text).strip()
    except Exception as e:
        return ""

def extract_skills(resume_text):
    text = resume_text.lower()
    found = set()
    for skill in SAMPLE_SKILLS:
        if re.search(r'\b' + re.escape(skill.lower()) + r'\b', text):
            found.add(skill)
    # also try to find camelCase / badges like "React" etc via capitalized tokens
    capital_words = re.findall(r'\b[A-Z][a-zA-Z0-9+#\.\-]{1,}\b', resume_text)
    for w in capital_words:
        if w.lower() in SAMPLE_SKILLS:
            found.add(w.lower())
    return sorted(found)

def chunk_text(text, max_chars=800):
    # naive chunking by sentences
    sents = nltk.sent_tokenize(text)
    chunks = []
    cur = ""
    for s in sents:
        if len(cur) + len(s) + 1 > max_chars:
            if cur:
                chunks.append(cur.strip())
            cur = s
        else:
            cur += " " + s
    if cur.strip():
        chunks.append(cur.strip())
    return chunks

def generate_feedback(prompt, max_len=500):
    """
    Uses the Gemini API to generate text feedback.
    """
    try:
        # Configuration for concise, factual answers (low temperature)
        config = genai.types.GenerationConfig(max_output_tokens=max_len, temperature=0.2)
        response = gen_model.generate_content(prompt, generation_config=config)
        return response.text
    except Exception as e:
        st.error(f"Gemini API error: {e}")
        return f"Error generating response: {e}"

def get_embeddings(texts):
    """
    Generates embeddings for a list of texts using the Gemini Embedding API.
    """
    if isinstance(texts, str):
        texts = [texts]
    try:
        # Use the model name string directly with the genai.embed_content function
        result = genai.embed_content(
        model=embed_model_name,
        content=texts,
        task_type="SEMANTIC_SIMILARITY")
    # The new API returns a dict with `embedding` or `data`
        if isinstance(result, dict) and "embedding" in result:
            return np.array(result["embedding"])
        elif hasattr(result, "embedding"):
            return np.array(result.embedding)
        else:
            return np.array([])

    except Exception as e:
        st.error(f"Gemini Embedding API error: {e}")
        return np.array([])

def semantic_job_match(resume_text, job_desc_text):
    """
    Computes semantic similarity between resume and job description.
    """
    # Use RETRIEVAL_DOCUMENT for the corpus (resume) and RETRIEVAL_QUERY for the query (job)
    # For simplicity here, we'll use SEMANTIC_SIMILARITY for both
    resume_chunks = chunk_text(resume_text, max_chars=700)
    job_emb = get_embeddings(job_desc_text)
    resume_embs = get_embeddings(resume_chunks)
    
    # Handle potential embedding failures
    if job_emb.size == 0 or resume_embs.size == 0:
        st.error("Failed to generate embeddings. Cannot compute match score.")
        return 0, [], np.array([])
        
    # Calculate cosine similarity (job_emb is (1, D), resume_embs is (N, D))
    # The result 'sims' will be a (1, N) array, so we take the first (and only) row
    sims = cosine_similarity(job_emb, resume_embs)[0]
    
    # top-k matching sentences
    topk_idx = np.argsort(-sims)[:5]
    top_matches = [(resume_chunks[int(i)], float(sims[int(i)])) for i in topk_idx if sims[int(i)] > 0]
    
    # compute an aggregate match score (0-100)
    score = float(np.mean(sims)) if len(sims) > 0 else 0.0
    score_scaled = int(min(100, max(0, score * 100))) # rough scaling
    return score_scaled, top_matches, sims

def rewrite_bullet_star(bullet_text):
    # Ask model to rewrite a bullet into a STAR-format accomplishment
    prompt = f"Rewrite the following resume bullet into a concise STAR-format accomplishment (one line):\n\nBullet: {bullet_text}\n\nSTAR (Situation Task Action Result):"
    # Give it a bit more room than flan-t5
    return generate_feedback(prompt, max_len=150)

def generate_interview_questions(role_type, n=5):
    prompt = f"Generate {n} interview questions for a {role_type} role. Mix of behavioral and technical where appropriate."
    q = generate_feedback(prompt, max_len=350) # More tokens for better questions
    # try to split into questions
    questions = re.split(r'\n+', q.strip())
    # fallback splitting by punctuation
    if len(questions) <= 1:
        questions = re.split(r'\d+\.\s*', q)
    questions = [qq.strip() for qq in questions if qq.strip() and len(qq) > 10]
    # Clean up numbering
    questions = [re.sub(r'^\d+\.\s*', '', qq) for qq in questions]
    return questions[:n]

def evaluate_answer(question, user_answer, resume_text=""):
    # Evaluate the candidate answer with suggestions and a score out of 10
    prompt = (
        f"You are a helpful interview coach. Evaluate the following interview answer. Provide (1) a numeric score from 1-10, (2) a short explanation for the score, "
        f"and (3) 3 actionable improvements to make the answer stronger.\n\nQuestion: {question}\n\nAnswer: {user_answer}\n\n"
        f"Also mention any resume points that could be used to improve the answer if resume information is available:\n{resume_text}\n\n"
        f"Format the output strictly as:\nScore: <score>/10\nExplanation: <text>\nImprovements:\n1. ...\n2. ...\n3. ..."
    )
    # More tokens for detailed feedback
    return generate_feedback(prompt, max_len=400) 

def generate_cover_letter(resume_text, job_desc, name="Candidate"):
    prompt = f"Write a concise, professional cover letter for {name} applying to the job described below. Use the resume content to highlight top relevant skills and achievements. The letter should be 3-4 paragraphs.\n\nJob description:\n{job_desc}\n\nResume:\n{resume_text}\n\nCover Letter:"
    return generate_feedback(prompt, max_len=600) # More tokens for a full letter

# ---------- Streamlit UI ----------
st.title("💼 AI Resume & Interview Assistant — Advanced (Gemini)")
st.sidebar.header("Modes")
mode = st.sidebar.radio("Select mode", ["Resume Upload & Feedback", "Job Match & Suggestions", "Mock Interview", "Rewrite / Polishing", "Cover Letter", "Chat"])

# global session state
if "history" not in st.session_state:
    st.session_state.history = []

col1, col2 = st.columns([2,1])

# ---------- Resume Upload & Feedback ----------
if mode == "Resume Upload & Feedback":
    st.header("Upload your resume (PDF) or paste text")
    uploaded_file = st.file_uploader("Upload resume PDF or TXT", type=['pdf','txt'])
    resume_text = ""
    if uploaded_file is not None:
        if uploaded_file.type == "application/pdf" or uploaded_file.name.lower().endswith(".pdf"):
            bytes_data = uploaded_file.read()
            resume_text = read_pdf(bytes_data)
            if not resume_text:
                st.warning("Could not extract text from this PDF. Try saving as text or paste the resume.")
        else:
            resume_text = uploaded_file.getvalue().decode("utf-8")
    pasted = st.text_area("Or paste your resume text here (will override upload if present):", height=300)
    if pasted.strip():
        resume_text = pasted

    if resume_text.strip():
        st.subheader("Parsed Resume Snapshot")
        st.write(resume_text[:1500] + ("..." if len(resume_text)>1500 else ""))
        if st.button("Extract Skills & Give Feedback"):
            with st.spinner("Analyzing resume... (This may take a moment with Gemini)"):
                skills = extract_skills(resume_text)
                st.success(f"Detected skills: {', '.join(skills) if skills else 'No common skills detected — consider adding technical keywords.'}")
                # generate feedback
                fb_prompt = (
                    "You are an expert resume reviewer. Give concise, actionable feedback covering structure, "
                    "formatting, key missing sections, ATS keywords, and 5 specific suggestions to improve. "
                    f"Resume:\n{resume_text}\n\nFeedback:"
                )
                feedback = generate_feedback(fb_prompt, max_len=600) # More tokens for good feedback
                st.subheader("Detailed Feedback")
                st.write(feedback)
                st.session_state.history.append(("resume_feedback", feedback))
                # offer rewritten stronger bullets for lines that look like bullets
                bullets = re.findall(r'[-•\u2022]\s*(.+)', resume_text)
                if bullets:
                    st.subheader("Rewrite Example (STAR) for first 3 bullets")
                    for b in bullets[:3]:
                        rew = rewrite_bullet_star(b)
                        st.write("**Original:**", b)
                        st.write("**Rewritten:**", rew)
                        st.markdown("---")
                else:
                    st.info("No bullet-style lines detected. You can paste bullets for rewriting in the 'Rewrite / Polishing' mode.")
        # Download button for current resume text
        st.download_button("Download parsed resume as .txt", resume_text, file_name="resume_parsed.txt")

# ---------- Job Match & Suggestions ----------
elif mode == "Job Match & Suggestions":
    st.header("Compare resume to a job description")
    st.markdown("Upload/paste your resume (left) and the job description (right). The app computes a match score and highlights top matching resume sentences.")
    colA, colB = st.columns(2)
    with colA:
        r_upload = st.file_uploader("Resume PDF/TXT (left)", key="job_resume", type=['pdf','txt'])
        r_text = ""
        if r_upload:
            r_text = read_pdf(r_upload.read()) if r_upload.type=="application/pdf" or r_upload.name.lower().endswith(".pdf") else r_upload.getvalue().decode("utf-8")
        r_paste = st.text_area("Or paste resume here (overrides upload):", height=250, key="resume_paste2")
        if r_paste.strip():
            r_text = r_paste

    with colB:
        j_text = st.text_area("Paste job description here:", height=400)
        role = st.text_input("Role name (for context):", placeholder="e.g., Software Engineer, Data Scientist")

    if st.button("Compute Match Score"):
        if not r_text.strip() or not j_text.strip():
            st.error("Please provide both resume and job description.")
        else:
            with st.spinner("Computing semantic match..."):
                score, matches, sims = semantic_job_match(r_text, j_text)
                st.metric("Job Match Score (0-100)", score)
                st.subheader("Top matched resume snippets")
                for txt, s in matches:
                    st.write(f"- ({s:.2f}) {txt}")
                # suggest missing skills
                resume_skills = set(extract_skills(r_text))
                job_skills = set(re.findall(r'\b[a-zA-Z#+\-\.\d]{2,}\b', j_text.lower()))
                # intersect with SAMPLE_SKILLS
                job_skill_hits = set([s for s in SAMPLE_SKILLS if s in j_text.lower()])
                missing = sorted([s for s in job_skill_hits if s not in resume_skills])
                if missing:
                    st.warning("Suggested skills to add from job description: " + ", ".join(missing))
                else:
                    st.success("Your resume already contains most common keywords found in the job description (based on basic matching).")
                st.session_state.history.append(("job_match", f"Score {score}"))

# ---------- Mock Interview ----------
elif mode == "Mock Interview":
    st.header("Mock Interview")
    st.write("Generate interview questions and practice answers. Get scored feedback on each answer.")
    role_choice = st.selectbox("Select interview type", ["General HR", "Software Engineer", "Data Scientist", "Machine Learning Engineer", "Frontend Engineer", "Product Manager"])
    n_q = st.slider("Number of questions", min_value=3, max_value=10, value=5)
    if st.button("Generate Questions"):
        with st.spinner("Generating questions..."):
            qlist = generate_interview_questions(role_choice, n=n_q)
            st.session_state.interview_questions = qlist
            st.session_state.interview_index = 0
    if "interview_questions" in st.session_state:
        qlist = st.session_state.interview_questions
        idx = st.session_state.get("interview_index", 0)
        
        if idx >= len(qlist):
             st.success("End of questions. Generate more or switch mode.")
        else:
            st.subheader(f"Question {idx+1}/{len(qlist)}")
            st.write(qlist[idx])
            user_ans = st.text_area("Type your answer here:", key=f"ans_{idx}", height=200)
            coln1, coln2, coln3 = st.columns(3)
            if coln1.button("Submit Answer"):
                if not user_ans.strip():
                    st.warning("Please write an answer before submitting.")
                else:
                    with st.spinner("Evaluating your answer..."):
                        resume_text = st.text_area("Optional: paste resume text to allow referencing resume during evaluation:", height=60, key="eval_resume_area")
                        eval_out = evaluate_answer(qlist[idx], user_ans, resume_text)
                        st.subheader("Evaluation")
                        st.write(eval_out)
                        st.session_state.history.append(("interview_eval", eval_out))
            if coln2.button("Next Question"):
                if idx < len(qlist)-1:
                    st.session_state.interview_index = idx + 1
                    st.rerun() # Rerun to show the next question
                else:
                    st.session_state.interview_index = idx + 1
                    st.success("End of questions. Generate more or switch mode.")
                    st.rerun()
            if coln3.button("Rewrite Answer (improve)"):
                if not user_ans.strip():
                    st.warning("Please write an answer to improve.")
                else:
                    prompt = f"Improve and expand this interview answer to be more clear, structured (e.g., STAR), and professional. Keep it concise.\nQuestion: {qlist[idx]}\nAnswer: {user_ans}"
                    improved = generate_feedback(prompt, max_len=350)
                    st.subheader("Improved Answer")
                    st.write(improved)

# ---------- Rewrite / Polishing ----------
elif mode == "Rewrite / Polishing":
    st.header("Rewrite bullets, polish sentences, or convert bullets to STAR")
    input_text = st.text_area("Paste bullets or lines to rewrite (one per line):", height=300)
    action = st.selectbox("Action", ["Rewrite stronger bullets", "Convert to STAR format (one-line)", "Grammar & clarity polish"])
    if st.button("Run Rewrite"):
        if not input_text.strip():
            st.warning("Please paste text to rewrite.")
        else:
            out_blocks = []
            lines = [l.strip() for l in input_text.splitlines() if l.strip()]
            with st.spinner("Rewriting..."):
                for l in lines:
                    if action == "Convert to STAR format (one-line)":
                        out = rewrite_bullet_star(l)
                    elif action == "Grammar & clarity polish":
                        prompt = f"Polish this sentence for grammar, clarity and professional tone. Keep length similar.\n\nText: {l}\n\nPolished:"
                        out = generate_feedback(prompt, max_len=150)
                    else:
                        prompt = f"Rewrite the resume bullet to be more achievement-focused and quantify where possible. Keep one concise bullet.\n\nBullet: {l}\n\nRewritten:"
                        out = generate_feedback(prompt, max_len=150)
                    out_blocks.append(out)
            st.subheader("Results")
            for orig, new in zip(lines, out_blocks):
                st.write("**Original:**", orig)
                st.write("**New:**", new)
                st.markdown("---")
            st.download_button("Download rewritten text as .txt", "\n".join(out_blocks), file_name="rewrites.txt")

# ---------- Cover Letter ----------
elif mode == "Cover Letter":
    st.header("Generate a tailored cover letter")
    resume_area = st.text_area("Paste resume text (or key bullets):", height=300)
    job_area = st.text_area("Paste job description:", height=300)
    candidate_name = st.text_input("Your name for cover letter:", value="Candidate")
    if st.button("Generate Cover Letter"):
        if not resume_area.strip() or not job_area.strip():
            st.warning("Please provide both resume text and job description.")
        else:
            with st.spinner("Generating cover letter..."):
                letter = generate_cover_letter(resume_area, job_area, name=candidate_name)
                st.subheader("Cover Letter (editable)")
                st.text_area("Cover Letter", value=letter, height=500)
                st.download_button("Download cover letter", letter, file_name="cover_letter.txt")

# ---------- Chat ----------
elif mode == "Chat":
    st.header("General chat (resume & interview advice)")
    
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Display past messages
    for who, msg in st.session_state.chat_history:
        with st.chat_message(who):
            st.markdown(msg)

    user_msg = st.chat_input("Ask a question (tips, resume advice, interview)...")
    
    if user_msg:
        # Add user message to history and display it
        st.session_state.chat_history.append(("user", user_msg))
        with st.chat_message("user"):
            st.markdown(user_msg)
        
        # Generate assistant response
        with st.spinner("Thinking..."):
            prompt = f"You are a helpful career assistant. Answer concisely and give step-by-step suggestions if applicable.\n\nUser: {user_msg}\n\nAssistant:"
            response = generate_feedback(prompt, max_len=400)
            
            # Add assistant message to history and display it
            st.session_state.chat_history.append(("assistant", response))
            with st.chat_message("assistant"):
                st.markdown(response)

# ---------- Footer ----------
st.markdown("---")
st.caption("This app uses the Google Gemini API (gemini-1.5-flash & text-embedding-004) for high-quality results. Requires a `GOOGLE_API_KEY` in `st.secrets`.")