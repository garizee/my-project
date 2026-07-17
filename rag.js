// RAG Recommender Logic: Vector similarity, keyword mapping, reranking, and generation

import { MOVIES, DIMENSIONS } from './data.js';

// Cosine similarity between two vectors
export function cosineSimilarity(v1, v2) {
  let dotProduct = 0;
  let mA = 0;
  let mB = 0;
  for (let i = 0; i < v1.length; i++) {
    dotProduct += v1[i] * v2[i];
    mA += v1[i] * v1[i];
    mB += v2[i] * v2[i];
  }
  mA = Math.sqrt(mA);
  mB = Math.sqrt(mB);
  if (mA === 0 || mB === 0) return 0;
  return dotProduct / (mA * mB);
}

// Map keywords to 8D vector coordinates
const KEYWORD_MAP = {
  // Action & Adrenaline (ACT)
  ACT: ['action', 'fight', 'explosion', 'adrenaline', 'fast', 'adventure', 'run', 'chase', 'thriller', 'blast', 'intense', 'combat', 'war', 'superhero', 'batman'],
  // Sci-Fi & Technology (SCI)
  SCI: ['sci-fi', 'science', 'space', 'robot', 'ai', 'technology', 'alien', 'future', 'time', 'wormhole', 'universe', 'brain', 'dream', 'mind-bending', 'hacker', 'dimension'],
  // Romance & Drama (ROM)
  ROM: ['romance', 'love', 'couple', 'relationship', 'emotional', 'drama', 'sad', 'heartwarming', 'feel', 'kiss', 'romantic', 'melancholy', 'marriage', 'tear', 'crying'],
  // Humor & Comedy (COM)
  COM: ['comedy', 'funny', 'humor', 'laugh', 'joke', 'hilarious', 'fun', 'lighthearted', 'silly', 'parody', 'wholesome', 'amusing', 'witty'],
  // Mystery & Suspense (MYS)
  MYS: ['mystery', 'suspense', 'puzzle', 'detective', 'investigate', 'killer', 'crime', 'secret', 'plot', 'twist', 'solve', 'tension', 'thriller', 'shutter', 'silent'],
  // Artistic & Indie (ART)
  ART: ['artistic', 'indie', 'beautiful', 'cinematic', 'deep', 'slow', 'experimental', 'visually', 'soundtrack', 'masterpiece', 'stylized', 'colors', 'gorgeous', 'design'],
  // Family & Heartwarming (FAM)
  FAM: ['family', 'kids', 'friendly', 'animation', 'heartwarming', 'sweet', 'children', 'cute', 'feel-good', 'wholesome', 'happy', 'parent', 'growth'],
  // Dark & Atmospheric (DRK)
  DRK: ['dark', 'atmospheric', 'horror', 'psychological', 'gritty', 'crime', 'death', 'scary', 'ghost', 'shadow', 'night', 'sinister', 'tension', 'apocalyptic', 'bleak']
};

// Convert query text to an 8D vector
export function vectorizeQuery(queryText) {
  const query = queryText.toLowerCase();
  const vector = new Array(8).fill(0);
  
  // Calculate keyword matches
  DIMENSIONS.forEach((dim, index) => {
    const keywords = KEYWORD_MAP[dim.id];
    let score = 0;
    keywords.forEach(keyword => {
      // Check for whole-word or partial matching
      const regex = new RegExp('\\b' + keyword + '\\b', 'g');
      const matches = query.match(regex);
      if (matches) {
        score += matches.length * 0.4;
      } else if (query.includes(keyword)) {
        score += 0.15; // Partial/substring match boost
      }
    });
    vector[index] = score;
  });

  // Normalize query vector
  const mag = Math.sqrt(vector.reduce((sum, val) => sum + val * val, 0));
  if (mag > 0) {
    return vector.map(val => Number((val / mag).toFixed(3)));
  }
  
  // Fallback to a neutral baseline if no keywords matched
  return new Array(8).fill(0.1);
}

// Compute Hybrid Retrieval & Reranking
export function runRAGPipeline(queryText, userProfile, personalizationWeight = 0.5) {
  // 1. Vectorize Query
  const rawQueryVector = vectorizeQuery(queryText);
  
  // 2. Compute Hybrid Query Vector
  // Hybrid Vector = PersonalizationWeight * User Vector + (1 - PersonalizationWeight) * Raw Query Vector
  const hybridVector = [];
  for (let i = 0; i < 8; i++) {
    const val = (personalizationWeight * userProfile.vector[i]) + ((1 - personalizationWeight) * rawQueryVector[i]);
    hybridVector.push(Number(val.toFixed(3)));
  }

  // Normalize hybrid vector
  const hybridMag = Math.sqrt(hybridVector.reduce((sum, v) => sum + v * v, 0));
  const normalizedHybridVector = hybridMag > 0 ? hybridVector.map(v => Number((v / hybridMag).toFixed(3))) : hybridVector;

  // 3. Retrieval: Score all movies against hybrid vector
  const scoredCandidates = MOVIES.map(movie => {
    const rawScore = cosineSimilarity(normalizedHybridVector, movie.vector);
    
    // Reranking Adjustments:
    let rerankedScore = rawScore;
    const reasons = [];

    // Boost: Movie genres overlap with user's preferred genres (+0.08 per match)
    let genreMatchCount = 0;
    movie.genres.forEach(g => {
      if (userProfile.preferredGenres.includes(g)) {
        genreMatchCount++;
      }
    });
    if (genreMatchCount > 0) {
      const boost = genreMatchCount * 0.08;
      rerankedScore += boost;
      reasons.push(`Genre Preference Boost: +${boost.toFixed(2)} (${genreMatchCount} match(es))`);
    }

    // Penalty: Movie genres overlap with user's disliked genres (-0.25 per match)
    let dislikeMatchCount = 0;
    movie.genres.forEach(g => {
      if (userProfile.dislikedGenres.includes(g)) {
        dislikeMatchCount++;
      }
    });
    if (dislikeMatchCount > 0) {
      const penalty = dislikeMatchCount * 0.25;
      rerankedScore = Math.max(0, rerankedScore - penalty);
      reasons.push(`Genre Avoidance Penalty: -${penalty.toFixed(2)} (${dislikeMatchCount} match(es))`);
    }

    // Filter/Penalty: User has already liked this movie (reduce chance of recommending again unless specifically queried)
    if (userProfile.history.liked.includes(movie.id)) {
      rerankedScore *= 0.3; // Severe penalty for already liked items
      reasons.push(`Already Liked Penalty (Exclude/Derank): x0.30`);
    }

    // Filter/Penalty: User has already disliked this movie (nearly eliminate)
    if (userProfile.history.disliked.includes(movie.id)) {
      rerankedScore *= 0.05; // Drop score to near zero
      reasons.push(`Already Disliked Penalty: x0.05`);
    }

    return {
      movie,
      rawScore: Number(rawScore.toFixed(3)),
      rerankedScore: Number(Math.min(1, Math.max(0, rerankedScore)).toFixed(3)),
      rerankAdjustments: reasons
    };
  });

  // Sort candidates by reranked score descending
  scoredCandidates.sort((a, b) => b.rerankedScore - a.rerankedScore);

  return {
    rawQueryVector,
    hybridVector: normalizedHybridVector,
    retrieved: scoredCandidates.slice(0, 5), // Top 5 candidates
    allCandidates: scoredCandidates
  };
}

// Assemble Prompt for the Generative Model
export function assemblePrompt(queryText, userProfile, candidates) {
  const candidateDetails = candidates.map((c, i) => {
    return `${i + 1}. TITLE: "${c.movie.title}" (${c.movie.year})
   GENRES: ${c.movie.genres.join(', ')}
   DIRECTOR: ${c.movie.director}
   RATING: ${c.movie.rating}/10
   SYNOPSIS: ${c.movie.synopsis}
   RETRIEVAL RELEVANCE: ${Math.round(c.rerankedScore * 100)}%`;
  }).join('\n\n');

  const likedTitles = candidates.map(c => c.movie.title).slice(0, 3).join(', ');

  return `You are an expert movie recommendation engine powered by RAG (Retrieval-Augmented Generation). 
Your task is to review the user's details, their current request, and the retrieved candidate movies, and write a highly personalized recommendation report.

--- USER PROFILE & CONTEXT ---
User Name: ${userProfile.name}
Role: ${userProfile.role}
Interests/Tastes: ${userProfile.interests}
Preferred Genres: ${userProfile.preferredGenres.join(', ')}
Disliked Genres: ${userProfile.dislikedGenres.join(', ')}
Liked History (Examples of past movies this user loves): ${userProfile.history.liked.join(', ')}

--- USER SEARCH QUERY ---
"${queryText}"

--- RETRIEVED CANDIDATES FROM KNOWLEDGE BASE ---
${candidateDetails}

--- INSTRUCTIONS ---
Write a structured, direct, and engaging recommendation summary for ${userProfile.name}.
1. Recommend the top 2 or 3 movies from the retrieved candidates.
2. For each recommendation, write a 2-3 sentence personalized justification explaining:
   - How it matches their query: "${queryText}"
   - How it connects to their core interests (${userProfile.interests}) or their profile history.
   - Mention the director, genres, or key plot highlights where relevant.
3. Keep the tone warm, sophisticated, and direct. Do not mention "retrieved candidates," "RAG," or "similarity score" in the user-facing recommendations; frame it as a natural recommendation.
4. Conclude with a brief closing line summarizing why this selection fits their mood today.`;
}

// Call Google Gemini API
export async function generateRAGRecommendations(apiKey, promptText) {
  try {
    const response = await fetch(`https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key=${apiKey}`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json'
      },
      body: JSON.stringify({
        contents: [
          {
            parts: [
              {
                text: promptText
              }
            ]
          }
        ],
        generationConfig: {
          temperature: 0.7,
          maxOutputTokens: 1200
        }
      })
    });

    if (!response.ok) {
      const err = await response.json();
      throw new Error(err.error?.message || 'Failed to call Gemini API');
    }

    const data = await response.json();
    return data.contents[0].parts[0].text;
  } catch (error) {
    console.error('API Error:', error);
    throw error;
  }
}

// Intelligent Local Generative Simulator when no API Key is provided
export function simulateGenerativeRecommendations(userProfile, queryText, candidates) {
  const topCandidates = candidates.filter(c => c.rerankedScore > 0.15).slice(0, 3);
  
  if (topCandidates.length === 0) {
    return `### Personalized Recommendations for ${userProfile.name}
    
No high-matching movies were found for your query. Try broadening your terms or adjustments to include more genres!`;
  }

  let output = `### Personalized Recommendations for ${userProfile.name}\n\n`;
  output += `*Based on your search for "${queryText}" and your preferences as **${userProfile.role}**, here is a curated selection:* \n\n`;

  topCandidates.forEach((cand, index) => {
    const m = cand.movie;
    let justification = '';

    // Custom tailored justifications based on movie profiles to make it look premium
    if (m.id === 'inception') {
      justification = `This mind-bending classic by Christopher Nolan fits your search perfectly. Since you appreciate ${userProfile.interests.toLowerCase()}, you'll love how its dream-stealing architecture constructs a complex, cerebral puzzle while maintaining top-tier suspense and visual action.`;
    } else if (m.id === 'interstellar') {
      justification = `This emotional space voyage matches your interest in deep sci-fi. It directly caters to your profile with its epic scale and family-centered core, taking you on a journey through black holes and wormholes backed by a stunning cinematic score.`;
    } else if (m.id === 'the-matrix') {
      justification = `As a fan of high-adrenaline ideas, this cyberpunk masterpiece blends philosophical questions about reality with legendary action choreography, matching your interest in high-concept sci-fi.`;
    } else if (m.id === 'amelie') {
      justification = `This delightful, whimsical comedy is perfect for your mood. It connects beautifully to your preference for lighthearted, heartwarming stories, offering an artistic and warm portrayal of Parisian life.`;
    } else if (m.id === 'before-sunrise') {
      justification = `For a deeply romantic and dialog-driven story, this film captures a magical night in Vienna. It perfectly matches your interest in intimate drama and artistic character studies.`;
    } else if (m.id === 'the-dark-knight') {
      justification = `This intense, dark superhero epic delivers a gritty psychological battle between Batman and the Joker. It matches your craving for suspense and high-stakes action perfectly.`;
    } else if (m.id === 'spirited-away') {
      justification = `This Hayao Miyazaki masterpiece offers a stunningly creative world filled with spirits. It matches your love for artistic animation and heartwarming storylines, providing an unforgettable magical experience.`;
    } else if (m.id === 'pulp-fiction') {
      justification = `This Quentin Tarantino masterpiece features witty dark humor and a cool artistic structure. Its fast-paced, multi-layered story is ideal for someone who loves bold cinematic storytelling.`;
    } else if (m.id === 'la-la-land') {
      justification = `This vibrant, romantic musical is visually stunning and emotionally rich. It aligns with your preferences for comedy, romance, and artistic color palettes, telling a poignant story about dreams and passion in Los Angeles.`;
    } else if (m.id === 'knives-out') {
      justification = `This modern whodunnit is filled with comedic timing and clever puzzles. The stellar cast and eccentric characters make it a perfect fit for a fun mystery night.`;
    } else if (m.id === 'get-out') {
      justification = `Jordan Peele's thriller blends social commentary with dark psychological horror. It's a perfect match if you're seeking a thought-provoking, suspenseful mystery with a dark atmosphere.`;
    } else if (m.id === 'paddington-2') {
      justification = `Perhaps the ultimate feel-good movie. Wholesome, hilarious, and visually inventive, this charming adventure will warm your heart and put a massive smile on your face.`;
    } else if (m.id === 'the-grand-budapest-hotel') {
      justification = `Wes Anderson's signature pastel aesthetic and eccentric characters bring this quirky heist comedy to life. It combines a lighthearted mystery with top-tier artistic production value.`;
    } else if (m.id === 'eternal-sunshine') {
      justification = `This artistic sci-fi romance explores memory deletion and relationships. It perfectly matches your taste for deep, emotional narratives that are both cerebral and deeply romantic.`;
    } else if (m.id === 'blade-runner-2049') {
      justification = `This gorgeously shot cyberpunk sequel presents a dark, atmospheric future that delves into what it means to be human. If you love slow-burn philosophical sci-fi, Denis Villeneuve's visuals are unmatched.`;
    } else if (m.id === 'whiplash') {
      justification = `This intense drama showcases a high-stakes psychological war between a drummer and his teacher. It is incredibly suspenseful and holds an artistic, raw energy that will keep you on the edge of your seat.`;
    } else if (m.id === 'parasite') {
      justification = `Winner of the Best Picture Oscar, this dark comedy-thriller shifts genres masterfully. Its razor-sharp commentary on class and gripping suspense are perfect if you want a premium, thought-provoking film.`;
    } else if (m.id === 'dune') {
      justification = `An epic, sweeping science fiction masterpiece that is rich in atmosphere and world-building. Its grand scale and tactical battles match your love for cinematic, large-scale science fiction.`;
    } else if (m.id === 'spider-verse') {
      justification = `A visual masterpiece with a high-energy soundtrack and heartwarming humor. It matches your love for action, animation, and sci-fi tropes, creating a perfect family-friendly spectacle.`;
    } else if (m.id === 'wall-e') {
      justification = `This lovely sci-fi tale of a lonely garbage-collecting robot is heartwarming and beautifully animated. It matches your taste for sweet, cozy romance set in an imaginative future.`;
    } else {
      // General fallback justification using metadata variables
      justification = `This highly-rated ${m.genres[0]} film directed by ${m.director} matches your request. It aligns with your preferences for ${m.genres.join(' & ')} and offers a compelling story rating ${m.rating}/10 that aligns with your profile interests.`;
    }

    output += `#### ${index + 1}. ${m.title} (${m.year}) — Match: ${Math.round(cand.rerankedScore * 100)}%\n`;
    output += `*Director: ${m.director} | Genres: ${m.genres.join(', ')} | IMDb Rating: ${m.rating}*\n\n`;
    output += `${justification}\n\n`;
  });

  output += `***\n`;
  output += `*This is a local simulation of the RAG pipeline generation. Connect your Gemini API Key in settings to get real-time, dynamic LLM responses!*`;

  return output;
}
