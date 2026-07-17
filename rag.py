# RAG Recommender Logic: Vector similarity, keyword mapping, reranking, and generation in Python

import math
import requests
from data import MOVIES, DIMENSIONS

# Cosine similarity between two lists of numbers
def cosine_similarity(v1, v2):
    dot_product = sum(a * b for a, b in zip(v1, v2))
    mag_a = math.sqrt(sum(a * a for a in v1))
    mag_b = math.sqrt(sum(b * b for b in v2))
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot_product / (mag_a * mag_b)

# Map keywords to 8D vector coordinates
KEYWORD_MAP = {
    # Action & Adrenaline (ACT)
    "ACT": ['action', 'fight', 'explosion', 'adrenaline', 'fast', 'adventure', 'run', 'chase', 'thriller', 'blast', 'intense', 'combat', 'war', 'superhero', 'batman'],
    # Sci-Fi & Technology (SCI)
    "SCI": ['sci-fi', 'science', 'space', 'robot', 'ai', 'technology', 'alien', 'future', 'time', 'wormhole', 'universe', 'brain', 'dream', 'mind-bending', 'hacker', 'dimension'],
    # Romance & Drama (ROM)
    "ROM": ['romance', 'love', 'couple', 'relationship', 'emotional', 'drama', 'sad', 'heartwarming', 'feel', 'kiss', 'romantic', 'melancholy', 'marriage', 'tear', 'crying'],
    # Humor & Comedy (COM)
    "COM": ['comedy', 'funny', 'humor', 'laugh', 'joke', 'hilarious', 'fun', 'lighthearted', 'silly', 'parody', 'wholesome', 'amusing', 'witty'],
    # Mystery & Suspense (MYS)
    "MYS": ['mystery', 'suspense', 'puzzle', 'detective', 'investigate', 'killer', 'crime', 'secret', 'plot', 'twist', 'solve', 'tension', 'thriller', 'shutter', 'silent'],
    # Artistic & Indie (ART)
    "ART": ['artistic', 'indie', 'beautiful', 'cinematic', 'deep', 'slow', 'experimental', 'visually', 'soundtrack', 'masterpiece', 'stylized', 'colors', 'gorgeous', 'design'],
    # Family & Heartwarming (FAM)
    "FAM": ['family', 'kids', 'friendly', 'animation', 'heartwarming', 'sweet', 'children', 'cute', 'feel-good', 'wholesome', 'happy', 'parent', 'growth'],
    # Dark & Atmospheric (DRK)
    "DRK": ['dark', 'atmospheric', 'horror', 'psychological', 'gritty', 'crime', 'death', 'scary', 'ghost', 'shadow', 'night', 'sinister', 'tension', 'apocalyptic', 'bleak']
}

# Convert query text to an 8D vector
def vectorize_query(query_text):
    query = query_text.lower()
    vector = [0.0] * 8
    
    # Calculate keyword matches
    for idx, dim in enumerate(DIMENSIONS):
        keywords = KEYWORD_MAP[dim["id"]]
        score = 0.0
        for keyword in keywords:
            # Simple keyword occurrence check
            count = query.count(keyword)
            if count > 0:
                score += count * 0.4
            elif keyword in query:
                score += 0.15
        vector[idx] = score

    # Normalize query vector
    mag = math.sqrt(sum(v * v for v in vector))
    if mag > 0:
        return [round(v / mag, 3) for v in vector]
    
    # Fallback to a neutral baseline if no keywords matched
    return [0.1] * 8

# Compute Hybrid Retrieval & Reranking
def run_rag_pipeline(query_text, user_profile, personalization_weight=0.5):
    # 1. Vectorize Query
    raw_query_vector = vectorize_query(query_text)
    
    # 2. Compute Hybrid Query Vector
    # Hybrid Vector = PersonalizationWeight * User Vector + (1 - PersonalizationWeight) * Raw Query Vector
    hybrid_vector = []
    for i in range(8):
        val = (personalization_weight * user_profile["vector"][i]) + ((1.0 - personalization_weight) * raw_query_vector[i])
        hybrid_vector.append(round(val, 3))

    # Normalize hybrid vector
    hybrid_mag = math.sqrt(sum(v * v for v in hybrid_vector))
    normalized_hybrid_vector = [round(v / hybrid_mag, 3) for v in hybrid_vector] if hybrid_mag > 0 else hybrid_vector

    # 3. Retrieval: Score all movies against hybrid vector
    scored_candidates = []
    for movie in MOVIES:
        raw_score = cosine_similarity(normalized_hybrid_vector, movie["vector"])
        
        # Reranking Adjustments:
        reranked_score = raw_score
        reasons = []

        # Boost: Movie genres overlap with user's preferred genres (+0.08 per match)
        genre_match_count = sum(1 for g in movie["genres"] if g in user_profile["preferredGenres"])
        if genre_match_count > 0:
            boost = genre_match_count * 0.08
            reranked_score += boost
            reasons.append(f"Genre Preference Boost: +{boost:.2f} ({genre_match_count} match(es))")

        # Penalty: Movie genres overlap with user's disliked genres (-0.25 per match)
        dislike_match_count = sum(1 for g in movie["genres"] if g in user_profile["dislikedGenres"])
        if dislike_match_count > 0:
            penalty = dislike_match_count * 0.25
            reranked_score = max(0.0, reranked_score - penalty)
            reasons.append(f"Genre Avoidance Penalty: -{penalty:.2f} ({dislike_match_count} match(es))")

        # Filter/Penalty: User has already liked this movie (reduce score significantly)
        if movie["id"] in user_profile["history"]["liked"]:
            reranked_score *= 0.3
            reasons.append("Already Liked Penalty (Exclude/Derank): x0.30")

        # Filter/Penalty: User has already disliked this movie (reduce score to near zero)
        if movie["id"] in user_profile["history"]["disliked"]:
            reranked_score *= 0.05
            reasons.append("Already Disliked Penalty: x0.05")

        scored_candidates.append({
            "movie": movie,
            "rawScore": round(raw_score, 3),
            "rerankedScore": round(min(1.0, max(0.0, reranked_score)), 3),
            "rerankAdjustments": reasons
        })

    # Sort candidates by reranked score descending
    scored_candidates.sort(key=lambda x: x["rerankedScore"], reverse=True)

    return {
        "rawQueryVector": raw_query_vector,
        "hybridVector": normalized_hybrid_vector,
        "retrieved": scored_candidates[:5],  # Top 5 candidates
        "allCandidates": scored_candidates
    }

# Assemble Prompt for the Generative Model
def assemble_prompt(query_text, user_profile, candidates):
    candidate_details = []
    for i, c in enumerate(candidates):
        m = c["movie"]
        candidate_details.append(
            f"{i + 1}. TITLE: \"{m['title']}\" ({m['year']})\n"
            f"   GENRES: {', '.join(m['genres'])}\n"
            f"   DIRECTOR: {m['director']}\n"
            f"   RATING: {m['rating']}/10\n"
            f"   SYNOPSIS: {m['synopsis']}\n"
            f"   RETRIEVAL RELEVANCE: {int(c['rerankedScore'] * 100)}%"
        )
    candidate_details_str = "\n\n".join(candidate_details)

    return (
        "You are an expert movie recommendation engine powered by RAG (Retrieval-Augmented Generation).\n"
        "Your task is to review the user's details, their current request, and the retrieved candidate movies, and write a highly personalized recommendation report.\n\n"
        "--- USER PROFILE & CONTEXT ---\n"
        f"User Name: {user_profile['name']}\n"
        f"Role: {user_profile['role']}\n"
        f"Interests/Tastes: {user_profile['interests']}\n"
        f"Preferred Genres: {', '.join(user_profile['preferredGenres'])}\n"
        f"Disliked Genres: {', '.join(user_profile['dislikedGenres'])}\n"
        f"Liked History (Examples of past movies this user loves): {', '.join(user_profile['history']['liked'])}\n\n"
        "--- USER SEARCH QUERY ---\n"
        f"\"{query_text}\"\n\n"
        "--- RETRIEVED CANDIDATES FROM KNOWLEDGE BASE ---\n"
        f"{candidate_details_str}\n\n"
        "--- INSTRUCTIONS ---\n"
        f"Write a structured, direct, and engaging recommendation summary for {user_profile['name']}.\n"
        "1. Recommend the top 2 or 3 movies from the retrieved candidates.\n"
        "2. For each recommendation, write a 2-3 sentence personalized justification explaining:\n"
        f"   - How it matches their query: \"{query_text}\"\n"
        f"   - How it connects to their core interests ({user_profile['interests']}) or their profile history.\n"
        "   - Mention the director, genres, or key plot highlights where relevant.\n"
        "3. Keep the tone warm, sophisticated, and direct. Do not mention \"retrieved candidates,\" \"RAG,\" or \"similarity score\" in the user-facing recommendations; frame it as a natural recommendation.\n"
        "4. Conclude with a brief closing line summarizing why this selection fits their mood today."
    )

# Call Google Gemini API
def generate_rag_recommendations(api_key, prompt_text):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
    payload = {
        "contents": [
            {
                "parts": [
                    {
                        "text": prompt_text
                    }
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.7,
            "maxOutputTokens": 1200
        }
    }
    
    response = requests.post(url, json=payload, headers={"Content-Type": "application/json"})
    if response.status_code != 200:
        try:
            err_msg = response.json().get("error", {}).get("message", "API Request failed")
        except Exception:
            err_msg = response.text
        raise Exception(err_msg)

    data = response.json()
    return data["contents"][0]["parts"][0]["text"]

# Intelligent Local Generative Simulator when no API Key is provided
def simulate_generative_recommendations(user_profile, query_text, candidates):
    top_candidates = [c for c in candidates if c["rerankedScore"] > 0.15][:3]
    
    if not top_candidates:
        return (
            f"### Personalized Recommendations for {user_profile['name']}\n\n"
            "No high-matching movies were found for your query. Try broadening your terms or adjustments to include more genres!"
        )

    output = f"### Personalized Recommendations for {user_profile['name']}\n\n"
    output += f"*Based on your search for \"{query_text}\" and your preferences as **{user_profile['role']}**, here is a curated selection:* \n\n"

    for i, cand in enumerate(top_candidates):
        m = cand["movie"]
        m_id = m["id"]
        justification = ""

        if m_id == 'inception':
            justification = f"This mind-bending classic by Christopher Nolan fits your search perfectly. Since you appreciate {user_profile['interests'].lower()}, you'll love how its dream-stealing architecture constructs a complex, cerebral puzzle while maintaining top-tier suspense and visual action."
        elif m_id == 'interstellar':
            justification = f"This emotional space voyage matches your interest in deep sci-fi. It directly caters to your profile with its epic scale and family-centered core, taking you on a journey through black holes and wormholes backed by a stunning cinematic score."
        elif m_id == 'the-matrix':
            justification = f"As a fan of high-adrenaline ideas, this cyberpunk masterpiece blends philosophical questions about reality with legendary action choreography, matching your interest in high-concept sci-fi."
        elif m_id == 'amelie':
            justification = f"This delightful, whimsical comedy is perfect for your mood. It connects beautifully to your preference for lighthearted, heartwarming stories, offering an artistic and warm portrayal of Parisian life."
        elif m_id == 'before-sunrise':
            justification = f"For a deeply romantic and dialog-driven story, this film captures a magical night in Vienna. It perfectly matches your interest in intimate drama and artistic character studies."
        elif m_id == 'the-dark-knight':
            justification = f"This intense, dark superhero epic delivers a gritty psychological battle between Batman and the Joker. It matches your craving for suspense and high-stakes action perfectly."
        elif m_id == 'spirited-away':
            justification = f"This Hayao Miyazaki masterpiece offers a stunningly creative world filled with spirits. It matches your love for artistic animation and heartwarming storylines, providing an unforgettable magical experience."
        elif m_id == 'pulp-fiction':
            justification = f"This Quentin Tarantino masterpiece features witty dark humor and a cool artistic structure. Its fast-paced, multi-layered story is ideal for someone who loves bold cinematic storytelling."
        elif m_id == 'la-la-land':
            justification = f"This vibrant, romantic musical is visually stunning and emotionally rich. It aligns with your preferences for comedy, romance, and artistic color palettes, telling a poignant story about dreams and passion in Los Angeles."
        elif m_id == 'knives-out':
            justification = f"This modern whodunnit is filled with comedic timing and clever puzzles. The stellar cast and eccentric characters make it a perfect fit for a fun mystery night."
        elif m_id == 'get-out':
            justification = f"Jordan Peele's thriller blends social commentary with dark psychological horror. It's a perfect match if you're seeking a thought-provoking, suspenseful mystery with a dark atmosphere."
        elif m_id == 'paddington-2':
            justification = f"Perhaps the ultimate feel-good movie. Wholesome, hilarious, and visually inventive, this charming adventure will warm your heart and put a massive smile on your face."
        elif m_id == 'the-grand-budapest-hotel':
            justification = f"Wes Anderson's signature pastel aesthetic and eccentric characters bring this quirky heist comedy to life. It combines a lighthearted mystery with top-tier artistic production value."
        elif m_id == 'eternal-sunshine':
            justification = f"This artistic sci-fi romance explores memory deletion and relationships. It perfectly matches your taste for deep, emotional narratives that are both cerebral and deeply romantic."
        elif m_id == 'blade-runner-2049':
            justification = f"This gorgeously shot cyberpunk sequel presents a dark, atmospheric future that delves into what it means to be human. If you love slow-burn philosophical sci-fi, Denis Villeneuve's visuals are unmatched."
        elif m_id == 'whiplash':
            justification = f"This intense drama showcases a high-stakes psychological war between a drummer and his teacher. It is incredibly suspenseful and holds an artistic, raw energy that will keep you on the edge of your seat."
        elif m_id == 'parasite':
            justification = f"Winner of the Best Picture Oscar, this dark comedy-thriller shifts genres masterfully. Its razor-sharp commentary on class and gripping suspense are perfect if you want a premium, thought-provoking film."
        elif m_id == 'dune':
            justification = f"An epic, sweeping science fiction masterpiece that is rich in atmosphere and world-building. Its grand scale and tactical battles match your love for cinematic, large-scale science fiction."
        elif m_id == 'spider-verse':
            justification = f"A visual masterpiece with a high-energy soundtrack and heartwarming humor. It matches your love for action, animation, and sci-fi tropes, creating a perfect family-friendly spectacle."
        elif m_id == 'wall-e':
            justification = f"This lovely sci-fi tale of a lonely garbage-collecting robot is heartwarming and beautifully animated. It matches your taste for sweet, cozy romance set in an imaginative future."
        else:
            justification = f"This highly-rated {m['genres'][0]} film directed by {m['director']} matches your request. It aligns with your preferences for {', '.join(m['genres'])} and offers a compelling story rating {m['rating']}/10 that aligns with your profile interests."

        output += f"#### {i + 1}. {m['title']} ({m['year']}) — Match: {int(cand['rerankedScore'] * 100)}%\n"
        output += f"*Director: {m['director']} | Genres: {', '.join(m['genres'])} | IMDb Rating: {m['rating']}*\n\n"
        output += f"{justification}\n\n"

    output += "***\n"
    output += "*This is a local simulation of the RAG pipeline generation. Connect your Gemini API Key in the sidebar settings to get real-time, dynamic LLM responses!*"

    return output
