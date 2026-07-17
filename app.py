# RAG Personalized Recommendation System & Visualizer using Streamlit

import streamlit as st
import pandas as pd
import math
from data import MOVIES, DEFAULT_PROFILES, DIMENSIONS
from rag import run_rag_pipeline, assemble_prompt, generate_rag_recommendations, simulate_generative_recommendations

# 1. Configure Streamlit Page
st.set_page_config(
    page_title="PersonaRAG - Personalized Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Inject Premium Custom Styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&display=swap');
    
    html, body, [data-testid="stSidebar"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    h1, h2, h3, h4 {
        font-family: 'Outfit', sans-serif;
        font-weight: 700;
    }
    
    /* Header Card styling */
    .header-box {
        background: linear-gradient(135deg, #9b5de5 0%, #00d2ff 100%);
        padding: 1.75rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px 0 rgba(155, 93, 229, 0.2);
        text-align: center;
        color: white;
    }
    
    /* Glassmorphic recommendation panel container */
    .section-box {
        background: rgba(15, 21, 36, 0.4);
        border: 1px solid rgba(255, 255, 255, 0.08);
        padding: 1.5rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
    }
    
    /* Matching badges */
    .score-badge-green {
        background: rgba(0, 245, 212, 0.15);
        color: #00f5d4;
        padding: 3px 8px;
        border-radius: 6px;
        font-weight: 700;
        font-size: 0.8rem;
    }
    .score-badge-purple {
        background: rgba(155, 93, 229, 0.15);
        color: #9b5de5;
        padding: 3px 8px;
        border-radius: 6px;
        font-weight: 700;
        font-size: 0.8rem;
    }
    
    /* Movie Card styles */
    .movie-card {
        background: rgba(255, 255, 255, 0.02);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 1.25rem;
        margin-bottom: 1rem;
        transition: transform 0.3s ease;
    }
</style>
""", unsafe_allow_html=True)

# 3. Session State Initialization
if "profiles" not in st.session_state:
    st.session_state.profiles = [dict(p) for p in DEFAULT_PROFILES] # local editable copy

if "query_value" not in st.session_state:
    st.session_state.query_value = "A mind-bending sci-fi thriller with a dark, atmospheric tone"

# 4. Feedback Math Vector Adjustment
def handle_feedback(movie_id, action, profile_id):
    profile = next(p for p in st.session_state.profiles if p["id"] == profile_id)
    movie = next(m for m in MOVIES if m["id"] == movie_id)
    
    # Toggle states
    if action == "like":
        if movie_id in profile["history"]["liked"]:
            profile["history"]["liked"].remove(movie_id)
        else:
            profile["history"]["liked"].append(movie_id)
            if movie_id in profile["history"]["disliked"]:
                profile["history"]["disliked"].remove(movie_id)
            
            # Shift taste vector towards movie vector
            for i in range(8):
                profile["vector"][i] = max(0.0, profile["vector"][i] + 0.15 * movie["vector"][i])
    elif action == "dislike":
        if movie_id in profile["history"]["disliked"]:
            profile["history"]["disliked"].remove(movie_id)
        else:
            profile["history"]["disliked"].append(movie_id)
            if movie_id in profile["history"]["liked"]:
                profile["history"]["liked"].remove(movie_id)
            
            # Shift taste vector away from movie vector
            for i in range(8):
                profile["vector"][i] = max(0.0, profile["vector"][i] - 0.15 * movie["vector"][i])
                
    # Normalize profile vector
    mag = math.sqrt(sum(v * v for v in profile["vector"]))
    if mag > 0:
        profile["vector"] = [round(v / mag, 3) for v in profile["vector"]]

# 5. HEADER
st.markdown("""
<div class="header-box">
    <h1 style="margin: 0; font-size: 2.2rem;">🎬 PersonaRAG Recommender</h1>
    <p style="margin: 4px 0 0 0; font-size: 0.9rem; letter-spacing: 1.5px; opacity: 0.85; text-transform: uppercase;">
        Retrieval-Augmented Generation (RAG) & Dynamic Vector Feedback Visualizer
    </p>
</div>
""", unsafe_allow_html=True)

# 6. SIDEBAR: User profile configuration
st.sidebar.markdown("### 👤 Active User Profile")
profile_names = [p["name"] for p in st.session_state.profiles]
selected_name = st.sidebar.selectbox("Select User Profile", options=profile_names)
active_profile = next(p for p in st.session_state.profiles if p["name"] == selected_name)

st.sidebar.markdown(f"**Role:** {active_profile['role']}")
st.sidebar.caption(active_profile["interests"])

st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Taste Preference Vector (8D)")

# Render horizontal preference vectors
for idx, dim in enumerate(DIMENSIONS):
    val = active_profile["vector"][idx]
    pct = int(val * 100)
    st.sidebar.markdown(f"""
    <div style="margin-bottom: 0.4rem; font-size: 0.8rem;">
        <div style="display: flex; justify-content: space-between; margin-bottom: 2px;">
            <span style="color: #9ca3af;">{dim['name']}</span>
            <span style="color: #f3f4f6; font-weight:600;">{val:.2f}</span>
        </div>
        <div style="background: rgba(255,255,255,0.06); height: 6px; border-radius: 3px; overflow: hidden;">
            <div style="background: {dim['color']}; width: {pct}%; height: 100%;"></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📜 Profile Taste History")

# Loved Movies Badges
liked_names = []
for mid in active_profile["history"]["liked"]:
    m_match = next((m for m in MOVIES if m["id"] == mid), None)
    if m_match:
        liked_names.append(f"<span style='border: 1px solid #00f5d4; color: #00f5d4; padding: 2px 6px; border-radius: 4px; font-size: 0.75rem; margin-right: 4px; display: inline-block;'>{m_match['title']}</span>")
liked_str = " ".join(liked_names) if liked_names else "<span style='color: #6b7280; font-size: 0.75rem;'>No loved movies</span>"
st.sidebar.markdown(f"**Loved Movies:**<br>{liked_str}", unsafe_allow_html=True)

# Disliked Genres
disliked_names = [f"<span style='border: 1px solid #ff6b8b; color: #ff6b8b; padding: 2px 6px; border-radius: 4px; font-size: 0.75rem; margin-right: 4px; display: inline-block;'>{g}</span>" for g in active_profile["dislikedGenres"]]
disliked_str = " ".join(disliked_names) if disliked_names else "<span style='color: #6b7280; font-size: 0.75rem;'>None</span>"
st.sidebar.markdown(f"**Disliked Genres:**<br>{disliked_str}", unsafe_allow_html=True)

st.sidebar.markdown("---")
st.sidebar.markdown("### ⚙️ API Settings")
api_key_input = st.sidebar.text_input("Google Gemini API Key", type="password", help="Input your key to query the real Gemini API. Leave blank to run the local generative simulator.")

# 7. MAIN INTERFACE
st.markdown("### 🔍 Recommendation Query Console")

# Preset buttons
st.caption("Try presets:")
preset_cols = st.columns(4)
presets = [
    ("🌌 Dark Sci-Fi", "A mind-bending sci-fi thriller with a dark, atmospheric tone"),
    ("🧸 Family Animation", "Heartwarming comedy, wholesome animated movie for the family"),
    ("🎬 Artistic Drama", "Slow-burn indie mystery drama with visual artistic depth"),
    ("💖 Romantic Dramedy", "A cute romance with emotional drama and some laughs")
]

for idx, (label, val) in enumerate(presets):
    if preset_cols[idx].button(label, key=f"preset_btn_{idx}"):
        st.session_state.query_value = val

# Query Input Text Box
query_input = st.text_input("Enter natural language query", value=st.session_state.query_value, key="query_box_input", label_visibility="collapsed")
st.session_state.query_value = query_input

# Personalization Slider
personalization_weight = st.slider(
    "Personalization Mix (Hybrid Retrieval Ratio)",
    min_value=0.0,
    max_value=1.0,
    step=0.05,
    value=0.40,
    help="0.0 = Query only | 1.0 = Profile only. Adjusts how much the search vector weights what you typed versus who you are."
)

# 8. RUN PIPELINE CALCULATIONS
pipeline_output = run_rag_pipeline(query_input, active_profile, personalization_weight)

# 9. PIPELINE STAGE EXPLORER (TABS)
st.markdown("---")
st.markdown("### 🔄 Pipeline Stage Explorer")
st.caption("Inspect the active calculations happening at each step of the RAG pipeline.")

tab1, tab2, tab3, tab4 = st.tabs([
    "01. Query Embedding",
    "02. Vector Retrieval",
    "03. Prompt Augmentation",
    "04. LLM Generation"
])

with tab1:
    st.markdown("#### Embedding & Vector Fusion Mapping")
    st.caption("Converting natural language query text into an 8D semantic vector space and blending it with the Active User Profile Taste Vector.")
    
    col_q, col_p, col_h = st.columns(3)
    
    with col_q:
        st.markdown("**Raw Query Vector (from query keywords)**")
        df_q = pd.DataFrame({
            "Dimension": [d["name"] for d in DIMENSIONS],
            "Value": pipeline_output["rawQueryVector"]
        })
        st.dataframe(df_q, hide_index=True, use_container_width=True)
        
    with col_p:
        st.markdown("**User Preference Vector**")
        df_p = pd.DataFrame({
            "Dimension": [d["name"] for d in DIMENSIONS],
            "Value": active_profile["vector"]
        })
        st.dataframe(df_p, hide_index=True, use_container_width=True)
        
    with col_h:
        st.markdown("**Combined Hybrid Vector**")
        df_h = pd.DataFrame({
            "Dimension": [d["name"] for d in DIMENSIONS],
            "Value": pipeline_output["hybridVector"]
        })
        st.dataframe(df_h, hide_index=True, use_container_width=True)

with tab2:
    st.markdown("#### Retrieval Scoring Table (Top 10 candidates)")
    st.caption("Calculating cosine similarity scores between the hybrid search vector and all items in the Document Store catalog, adjusted dynamically by profile-specific genre rules.")
    
    table_rows = []
    for idx, c in enumerate(pipeline_output["allCandidates"][:10]):
        m = c["movie"]
        adjs = "<br>".join(c["rerankAdjustments"]) if c["rerankAdjustments"] else "None"
        table_rows.append({
            "Rank": f"#{idx+1}",
            "Movie Title": m["title"],
            "Genres": ", ".join(m["genres"]),
            "Raw Similarity": f"{c['rawScore']:.2f}",
            "Profile Rerank Adjustments": adjs,
            "Final Score": f"{c['rerankedScore']:.2f}"
        })
    
    df_retrieval = pd.DataFrame(table_rows)
    st.write(df_retrieval.to_html(escape=False, index=False), unsafe_allow_html=True)
    st.write("")

with tab3:
    st.markdown("#### Assembled Prompt Context")
    st.caption("Formatting the retrieved documents, the user metadata history, and instructions into a prompt to feed the LLM.")
    
    prompt_text = assemble_prompt(query_input, active_profile, pipeline_output["retrieved"])
    st.text_area("LLM Prompt Context Payload", value=prompt_text, height=280, disabled=True)

with tab4:
    st.markdown("#### Generative Pipeline Details")
    st.caption("The system sends the structured context prompt to the LLM to write custom personalized reasons for why each movie was chosen.")
    
    st.markdown(f"**Active LLM Model:** `{ 'gemini-2.5-flash (Live)' if api_key_input else 'Local Simulator Heuristic' }`")
    st.markdown(f"**Retrieved Candidate Documents:** `5 Movies Passed`")

# 10. GENERATED RESULTS & REC CARDS
st.markdown("---")
col_result, col_cards = st.columns([3, 2])

with col_result:
    st.markdown("### ✨ AI Personalized Recommendations")
    
    if api_key_input:
        with st.spinner("Calling Gemini API for reasoning..."):
            try:
                # Live Gemini API Generation
                prompt = assemble_prompt(query_input, active_profile, pipeline_output["retrieved"])
                reasoning_output = generate_rag_recommendations(api_key_input, prompt)
                st.markdown(reasoning_output)
            except Exception as e:
                st.error(f"Gemini API Error: {str(e)}")
                st.warning("Falling back to local simulator reasoning.")
                simulated_text = simulate_generative_recommendations(active_profile, query_input, pipeline_output["retrieved"])
                st.markdown(simulated_text)
    else:
        # Simulated RAG Generation
        simulated_text = simulate_generative_recommendations(active_profile, query_input, pipeline_output["retrieved"])
        st.markdown(simulated_text)

with col_cards:
    st.markdown("### 🎥 Recommended Candidates & Dynamic Feedback")
    st.caption("Rate recommendations to dynamically shift your preference vector.")
    
    for c in pipeline_output["retrieved"][:3]:
        m = c["movie"]
        is_liked = m["id"] in active_profile["history"]["liked"]
        is_disliked = m["id"] in active_profile["history"]["disliked"]
        
        # Styling active states
        card_border = "border-color: #00f5d4;" if is_liked else ("border-color: #ff6b8b;" if is_disliked else "")
        
        st.markdown(f"""
        <div class="movie-card" style="{card_border}">
            <div style="display: flex; justify-content: space-between; align-items: start;">
                <div>
                    <strong style="font-size: 1.1rem; color: #f3f4f6;">{m['title']} ({m['year']})</strong><br>
                    <span style="font-size: 0.75rem; color: #9ca3af;">Director: {m['director']}</span>
                </div>
                <span class="score-badge-green">Match: {int(c['rerankedScore'] * 100)}%</span>
            </div>
            <p style="font-size: 0.8rem; color: #9ca3af; margin-top: 0.5rem; margin-bottom: 0.5rem; line-height: 1.4;">
                {m['synopsis']}
            </p>
            <span style="font-size: 0.7rem; color: #6b7280; font-weight: 500;">{', '.join(m['genres'])}</span>
        </div>
        """, unsafe_allow_html=True)
        
        # Like/Dislike Button Row
        col_btn_l, col_btn_r = st.columns(2)
        
        like_btn_label = "👍 Liked" if is_liked else "👍 Like"
        dislike_btn_label = "👎 Disliked" if is_disliked else "👎 Dislike"
        
        if col_btn_l.button(like_btn_label, key=f"like_click_{m['id']}_{active_profile['id']}", use_container_width=True):
            handle_feedback(m["id"], "like", active_profile["id"])
            st.rerun()
            
        if col_btn_r.button(dislike_btn_label, key=f"dislike_click_{m['id']}_{active_profile['id']}", use_container_width=True):
            handle_feedback(m["id"], "dislike", active_profile["id"])
            st.rerun()
            
        st.write("")

# 11. CATALOG DOCUMENT STORE
st.markdown("---")
with st.expander("📂 Document Store Catalog (The RAG Knowledge Base - 35 Movies)"):
    st.caption("Explore the raw movie dataset synopses and their calibrated 8-Dimensional vectors.")
    
    catalog_cols = st.columns(3)
    for idx, m in enumerate(MOVIES):
        col_idx = idx % 3
        with catalog_cols[col_idx]:
            # Dot color mappings
            dots_html = ""
            for d_idx, dim in enumerate(DIMENSIONS):
                val = m["vector"][d_idx]
                opacity = 0.2 + val * 0.8
                dots_html += f'<span style="background-color: {dim["color"]}; width: 8px; height: 8px; border-radius: 50%; display: inline-block; margin-right: 4px; opacity: {opacity};" title="{dim["id"]}: {val:.2f}"></span>'
                
            st.markdown(f"""
            <div style="background: rgba(8, 11, 17, 0.4); border: 1px solid rgba(255,255,255,0.04); padding: 0.75rem 1rem; border-radius: 8px; margin-bottom: 0.5rem; height: 105px; display: flex; flex-direction: column; justify-content: space-between;">
                <div style="display: flex; justify-content: space-between; align-items: center; font-size: 0.85rem;">
                    <strong>{m['title']}</strong>
                    <span style="color: #00d2ff; font-weight:600;">{m['rating']} ★</span>
                </div>
                <div style="font-size: 0.7rem; color: #9ca3af; display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden;">
                    {m['synopsis']}
                </div>
                <div style="display: flex; justify-content: space-between; align-items: center; margin-top: 4px;">
                    <span style="font-size: 0.65rem; color: #6b7280;">{', '.join(m['genres'])}</span>
                    <div>{dots_html}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)
