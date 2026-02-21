import pickle
import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="GlowLogic", layout="wide")

# -------------------------------
# Load Data
# -------------------------------
@st.cache_data
def load_data():
    cosmetics = pd.read_csv("cosmetics.csv")
    cosmetics["Ingredients"] = cosmetics["Ingredients"].fillna("").astype(str)
    cosmetics["Price"] = pd.to_numeric(cosmetics["Price"], errors="coerce")
    cosmetics["Rank"] = pd.to_numeric(cosmetics["Rank"], errors="coerce").fillna(0)
    cosmetics = cosmetics.dropna(subset=["Price"])
    return cosmetics

# -------------------------------
# Load Pipelines
# -------------------------------
@st.cache_resource
def load_pipelines():
    with open("glowlogic_pipeline.pkl", "rb") as f:
        glow_pipe = pickle.load(f)

    with open("fashion_pipeline.pkl", "rb") as f:
        fashion_pipe = pickle.load(f)

    return glow_pipe, fashion_pipe

# -------------------------------
# Budget Bucket Function
# -------------------------------
def budget_bucket(price, low_th, mid_th):
    if price <= low_th:
        return "Low"
    elif price <= mid_th:
        return "Mid"
    return "High"

# -------------------------------
# Safety Warning Function
# -------------------------------
def safety_warning(ingredients_text, safety_rules):
    text = str(ingredients_text).lower()
    warnings = []

    for ing, msg in safety_rules.items():
        if ing in text:
            warnings.append(msg)

    return list(set(warnings))

# -------------------------------
# NEW: Detect Concern Function
# -------------------------------
def detect_concern(user_text, concern_keywords):
    """
    Takes user text and tries to map it to a known concern category
    using keywords stored in the pipeline.
    Example: "pimples" -> "acne"
    """
    t = str(user_text).lower()
    for concern, keywords in (concern_keywords or {}).items():
        for kw in keywords:
            if kw in t:
                return concern
    return None

# -------------------------------
# Skincare Recommendation Engine
# -------------------------------
def recommend_skincare(cosmetics, glow_pipe, skin_type, budget, concern_text):

    tfidf = glow_pipe["tfidf_vectorizer"]
    X = glow_pipe["tfidf_matrix"]
    thresholds = glow_pipe["budget_thresholds"]
    safety_rules = glow_pipe["safety_rules"]
    routine_steps = glow_pipe["routine_steps"]

    # NEW: Pull concern_map and concern_keywords from pipeline (if present)
    concern_map = glow_pipe.get("concern_map", {})
    concern_keywords = glow_pipe.get("concern_keywords", {})

    low_th = thresholds["low"]
    mid_th = thresholds["mid"]

    df = cosmetics.copy()
    df["BudgetCategory"] = df["Price"].apply(lambda p: budget_bucket(p, low_th, mid_th))

    # ---------------------------
    # NEW: Concern detection + query expansion
    # ---------------------------
    detected = detect_concern(concern_text, concern_keywords)

    extra_terms = ""
    if detected and detected in concern_map:
        extra_terms = " " + " ".join(concern_map[detected])

    expanded_query = (str(concern_text) + extra_terms).strip()

    # NLP Similarity (use expanded query)
    query_vec = tfidf.transform([expanded_query])
    sims = cosine_similarity(query_vec, X).flatten()
    df["Similarity"] = sims

    # Filter by skin type + budget
    if skin_type in df.columns:
        df = df[df[skin_type] == 1]

    df = df[df["BudgetCategory"] == budget]

    # Build routine step-by-step
    routine = []

    for step in routine_steps:
        step_df = df[df["Label"].str.lower() == step.lower()]
        if step_df.empty:
            continue

        best = step_df.sort_values(["Similarity", "Rank"], ascending=False).iloc[0]

        routine.append({
            "Step": step,
            "Product": best["Name"],
            "Brand": best["Brand"],
            "Price": best["Price"],
            "Rank": best["Rank"],
            "Safety": safety_warning(best["Ingredients"], safety_rules)
        })

    # NEW: return detected + expanded_query for UI display
    return routine, detected, expanded_query

# -------------------------------
# Fashion Recommendation Engine
# -------------------------------
def recommend_fashion(fashion_pipe, skin_tone, under_tone):

    key = (skin_tone.lower(), under_tone.lower())

    if key not in fashion_pipe["lookup"]:
        return None

    return fashion_pipe["lookup"][key]

# -------------------------------
# Streamlit UI
# -------------------------------
st.markdown(
    """
    <style>
    .stApp {
        background-color: #F9F7F2;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ✅ Center Logo Properly
col1, col2, col3 = st.columns([1, 1.5, 1])

with col2:
    st.image("logo.png", use_container_width=True)

# ✅ Center Title + Subtitle
st.markdown(
    "<h1 style='text-align:center; margin-top: -20px;'>✨ GlowLogics</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align:center; font-size:18px; margin-top: -10px;'>Skincare + Fashion Advisor</p>",
    unsafe_allow_html=True
)

st.divider()

cosmetics = load_data()
glow_pipe, fashion_pipe = load_pipelines()

col1, col2 = st.columns(2)

with col1:
    skin_type = st.selectbox("Skin Type", ["Oily", "Dry", "Normal", "Sensitive", "Combination"])
    budget = st.selectbox("Budget", ["Low", "Mid", "High"])
    concern_text = st.text_input("Concern (e.g., acne, dark spots,red mark)", "acne, pimples")

with col2:
    skin_tone = st.selectbox("Skin Tone", ["Very Fair", "Fair", "Medium", "Olive", "Brown"])
    under_tone = st.selectbox("Under Tone", ["Warm", "Cool", "Neutral"])

# --- Two action buttons ---
b1, b2 = st.columns(2)

with b1:
    glow_btn = st.button("🧴✨ Generate Glow Plan (Skincare)", use_container_width=True)

with b2:
    fashion_btn = st.button("👗🎨 Style Advisor (Fashion)", use_container_width=True)

# --- If user clicks Glow Plan ---
if glow_btn:
    st.subheader("🧴 Glow Plan — Skincare Recommendations")

    routine, detected, expanded_query = recommend_skincare(
        cosmetics=cosmetics,
        glow_pipe=glow_pipe,
        skin_type=skin_type,
        budget=budget,
        concern_text=concern_text
    )

    # NEW: show detected concern + expanded query (helps in presentation)
    st.info(f"Detected concern: {detected if detected else 'Not detected'}")
    
    if not routine:
        st.warning("No skincare products matched. Try changing concern/budget.")
    else:
        for item in routine:
            st.markdown(f"### {item['Step']}")
            st.write(f"**{item['Brand']} — {item['Product']}**")
            st.write(f"Price: ${item['Price']} | Rating: {item['Rank']}")

            if item.get("Safety"):
                st.write("⚠ Safety Warnings:")
                for w in item["Safety"]:
                    st.write("-", w)

# --- If user clicks Fashion Advisor ---
elif fashion_btn:
    st.subheader("👗 Style Advisor — Fashion Recommendation")

    fashion = recommend_fashion(fashion_pipe, skin_tone, under_tone)

    if fashion is None:
        st.warning("No fashion palette found.")

    else:
        # Recommended Colors
        recommended = fashion.get("Recommended Colors", "")
        avoid = fashion.get("Avoid Colors", "")

        if isinstance(recommended, list):
            recommended = ", ".join(recommended)

        if isinstance(avoid, list):
            avoid = ", ".join(avoid)

        st.success("🎨 Recommended Colors: " + recommended)
        st.error("🚫 Avoid Colors: " + avoid)

        # Patterns
        patterns = fashion.get("Recommended Patterns", "")
        if isinstance(patterns, list):
            patterns = ", ".join(patterns)

        st.info("👗 Patterns: " + patterns)

        # Materials
        materials = fashion.get("Recommended Materials", "")
        if isinstance(materials, list):
            materials = ", ".join(materials)

        st.info("🧵 Materials: " + materials)

        # Other Outputs
        st.write("💍 Jewelry Metal:", fashion.get("Recommended Jewelry Metal", ""))
        






