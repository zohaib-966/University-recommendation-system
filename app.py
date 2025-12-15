import streamlit as st
import pandas as pd
from recommender import prepare_data, recommend_universities
from pathlib import Path

# --- 1. CUSTOM CSS FOR STYLING (SEGMENTED FIX) ---
CUSTOM_CSS = """
<style>
/* 1. Main Page Configuration */
body {
    background-color: #f0f2f6; /* Light gray background */
}

/* 2. Customizing Streamlit Widgets */

/* --- SIDEBAR FILTERS (MultiSelect): DARK BOX / WHITE TEXT (High Contrast) --- */
.stMultiSelect {
    background-color: #004d40; /* Dark Teal background */
    border-radius: 15px; /* Bubble corners */
    padding: 10px;
    margin-bottom: 10px;
    box-shadow: 2px 2px 8px rgba(0, 0, 0, 0.2);
}
/* Aggressively force text inside the MultiSelect filters to be WHITE */
.stMultiSelect * {
    color: white !important; 
    -webkit-text-fill-color: white !important; 
}

/* --- MAIN SELECTBOX (Choose University): LIGHT BOX / DARK TEXT (For visibility) --- */
.stSelectbox {
    background-color: #e8f5e9; /* Light Green background */
    border-radius: 15px;
    padding: 10px;
    margin-bottom: 10px;
    box-shadow: 2px 2px 8px rgba(0, 0, 0, 0.1);
}
/* Aggressively force text inside the Selectbox to be DARK (black) */
.stSelectbox * {
    color: black !important; 
    -webkit-text-fill-color: black !important;
}
/* ----------------------------------------------------------------------------------- */


/* Ensure the label text (above the boxes) is readable */
label {
    color: #004d40; /* Dark color for labels */
    font-weight: bold;
}

/* 3. Custom Recommendation Card Style (Unchanged) */
.recommendation-card {
    background-color: #ffffff;
    border-left: 5px solid #4CAF50;
    border-radius: 10px;
    padding: 20px;
    margin-bottom: 20px;
    box-shadow: 4px 4px 15px rgba(0, 0, 0, 0.15);
    transition: transform 0.2s;
}

.recommendation-card:hover {
    transform: translateY(-5px);
    box-shadow: 6px 6px 20px rgba(0, 0, 0, 0.2);
}

.card-title {
    color: #004d40;
    font-size: 1.5em;
    font-weight: bold;
    margin-top: 0;
    margin-bottom: 5px;
}

.card-details {
    color: #555555;
    font-size: 0.95em;
    line-height: 1.6;
}

/* 4. Colorful Header and Button Styles (Unchanged) */
h1 {
    color: #00796b;
    border-bottom: 3px solid #00796b;
    padding-bottom: 5px;
}

h3 {
    color: #388e3c;
}

.stButton>button {
    background-color: #81c784;
    color: white;
    border-radius: 12px;
    padding: 10px 20px;
    font-size: 1.1em;
}

</style>
"""
# Inject the custom CSS into the Streamlit app
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# --- 2. FILE PATHS (RETAINED FOR FUNCTIONALITY) ---
BASE_DIR = Path(__file__).resolve().parent 
LOGO_PATH = BASE_DIR / "assets" / "university_logo.png" 
DATA_PATH = BASE_DIR / "data" / "universities.csv.csv"
# -----------------------------------------------------

# Load Data
df, sim_matrix = prepare_data(str(DATA_PATH)) 


# Header Section
col1, col2 = st.columns([1, 5])

with col1:
    st.image(str(LOGO_PATH), width=80)

with col2:
    st.title("🎓 University Recommendation System")
    st.caption("Find similar universities based on academics, size, and infrastructure")


# Sidebar Filters
st.sidebar.header("🔍 Filters")

# Define cleaned column names (as used in recommender.py)
uni_type_col = 'university_type'
location_col = 'location'
uni_name_col = 'university_name'
programs_col = 'programs_offered'
total_students_col = 'total_students'
total_faculty_col = 'total_faculty'


uni_type = st.sidebar.multiselect(
    "University Type",
    options=df[uni_type_col].unique(),
    default=df[uni_type_col].unique()
)

location_filter = st.sidebar.multiselect(
    "Location",
    options=df[location_col].unique(),
    default=df[location_col].unique()
)


filtered_df = df[(df[uni_type_col].isin(uni_type)) & (df[location_col].isin(location_filter))]


# Main Selection
st.subheader("🏫 Select a University")
selected_uni = st.selectbox(
    "Choose a university",
    filtered_df[uni_name_col].values
)


# Recommendation Button
if st.button("🔁 Recommend Similar Universities"):
    if selected_uni in filtered_df[uni_name_col].values:
        results = recommend_universities(df, sim_matrix, selected_uni)

        st.subheader("⭐ Recommended Universities")
        
        # Display results using custom HTML cards
        if not results.empty:
            for _, row in results.iterrows():
                # Construct the content for the stylish bubble card using HTML
                card_content = f"""
                <div class="recommendation-card">
                    <p class="card-title">🎓 {row[uni_name_col].title()}</p>
                    <div class="card-details">
                        <p>📍 Location: <b>{row[location_col]}</b></p>
                        <p>🏛 Type: {row[uni_type_col]}</p>
                        <p>📚 Programs: {row[programs_col]}</p>
                        <p>👨‍🎓 Students: {row[total_students_col]}</p>
                        <p>👩‍🏫 Faculty: {row[total_faculty_col]}</p>
                    </div>
                </div>
                """
                # Render the HTML card
                st.markdown(card_content, unsafe_allow_html=True)
                
        else:
            st.warning("Could not find recommendations for the selected university.")
    else:
        st.warning("Please select a university from the list.")


# Footer
st.markdown("---")
st.caption("Built with Machine Learning | Cosine Similarity | Streamlit")