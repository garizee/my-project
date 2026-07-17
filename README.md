# PersonaRAG - Streamlit Movie Recommendation & RAG Visualizer

This project is an interactive, python-based dashboard demonstrating **Retrieval-Augmented Generation (RAG)** applied to a **Personalized Recommendation System**. It runs using Streamlit and visualizes the mathematical and pipeline layers of RAG in real-time.

## Key Features

1. **User Profile Preferences & History**: Dynamic user profiles with specific liked/disliked genres, history, and an 8-Dimensional profile vector.
2. **8D Semantic Vector Space**: Both item catalogs (movies) and user queries are mapped to an 8-dimensional space representing:
   - **Action & Adrenaline** (ACT)
   - **Sci-Fi & Technology** (SCI)
   - **Romance & Drama** (ROM)
   - **Humor & Comedy** (COM)
   - **Mystery & Suspense** (MYS)
   - **Artistic & Indie** (ART)
   - **Family & Heartwarming** (FAM)
   - **Dark & Atmospheric** (DRK)
3. **Retrieval Pipeline**: Calculates cosine similarity between the query vector and the movie database, showing the step-by-step scores.
4. **Hybrid Reranking**: Modulates raw vector similarity scores based on user profile preferences (boosting preferred genres, penalizing disliked ones, and excluding already-liked titles).
5. **Augmented Prompt Generator**: Formats retrieved movies, user profile context, and search queries into a structured prompt.
6. **Gemini API Integration**: Uses a user-provided Gemini API key in the sidebar to query live reasoning, or falls back to a smart local text simulator.
7. **Active Feedback Loop**: Adapts the active user's preference vector dynamically based on "Like" or "Dislike" clicks, dynamically updating the profile in session state.

## Vector Math

### Cosine Similarity
To find the similarity between two vectors $\mathbf{A}$ and $\mathbf{B}$:
$$\text{Similarity}(\mathbf{A}, \mathbf{B}) = \frac{\mathbf{A} \cdot \mathbf{B}}{\|\mathbf{A}\| \|\mathbf{B}\|} = \frac{\sum_{i=1}^{n} A_i B_i}{\sqrt{\sum_{i=1}^{n} A_i^2} \sqrt{\sum_{i=1}^{n} B_i^2}}$$

This project implements this math natively in Python to deliver interactive search and reranking.

## Running Locally

Run the application using the following command inside the `rag-recommender` folder:

```bash
uv run --with streamlit --with pandas --with requests streamlit run app.py
```

Streamlit will launch, opening a tab in your local web browser at `http://localhost:8501`.
To use live generation, input your Google Gemini API Key in the settings input box in the sidebar.
