import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity


def prepare_data(path):
    df = pd.read_csv(path)

    # --- AGGRESSIVE COLUMN CLEANING ---
    df.columns = df.columns.str.lower()
    df.columns = df.columns.str.replace(r'[^a-zA-Z0-9\s]', ' ', regex=True)
    df.columns = df.columns.str.replace(r'\s+', '_', regex=True)
    df.columns = df.columns.str.strip('_')
    # ----------------------------------

    # --- FIX FOR VALUEERROR: Converting text to a numerical feature (program count) ---
    # This counts the number of program areas (assuming they are comma-separated)
    df['programs_count'] = df['programs_offered'].astype(str).str.split(',').apply(lambda x: len(x) if isinstance(x, list) else 0)
    # ---------------------------------------------------------------------------------

    # NOTE: All features below are now guaranteed to be numerical (using the new 'programs_count')
    features = df[[
        'total_students',
        'total_faculty',
        'number_of_campuses',
        'campus_area_acres',
        'programs_count',    # <-- Uses the new numerical column
        'qs_ranking_asia'
    ]]

    # Ensure all features are truly numeric before scaling (handles any remaining issues)
    features = features.apply(pd.to_numeric, errors='coerce').fillna(0)


    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)

    similarity_matrix = cosine_similarity(scaled)
    return df, similarity_matrix


def recommend_universities(df, similarity_matrix, uni_name, top_n=3):
    # The 'University Name' column must be referenced using the cleaned name: 'university_name'
    try:
        idx = df[df['university_name'] == uni_name].index[0] 
    except IndexError:
        return pd.DataFrame() 
        
    scores = list(enumerate(similarity_matrix[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    recommendations = []
    for i in scores[1:top_n+1]:
        recommendations.append(df.iloc[i[0]])

    return pd.DataFrame(recommendations)