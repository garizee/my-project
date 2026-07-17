// RAG Personalized Recommender - Main Application logic and UI interactions

import { MOVIES, DEFAULT_PROFILES, DIMENSIONS } from './data.js';
import { runRAGPipeline, assemblePrompt, generateRAGRecommendations, simulateGenerativeRecommendations } from './rag.js';

// Application State
let profiles = JSON.parse(JSON.stringify(DEFAULT_PROFILES)); // Deep copy to allow editing
let activeProfileIndex = 0;
let activeStep = 1; // RAG Pipeline Active visualizer tab
let pipelineResults = null; // Caches latest pipeline run results
let currentQuery = "A mind-bending sci-fi thriller with a dark, atmospheric tone";

// Helper: Get API Key
function getApiKey() {
  return localStorage.getItem('gemini_api_key') || '';
}

// Helper: Format Markdown to HTML for display
function renderMarkdown(text) {
  return text
    .replace(/^### (.*$)/gim, '<h3 style="color: var(--accent-cyan); font-family: var(--font-display); font-size: 1.25rem; font-weight:700; margin-top: 1.25rem; margin-bottom: 0.5rem;">$1</h3>')
    .replace(/^#### (.*$)/gim, '<h4 style="color: var(--text-primary); font-family: var(--font-display); font-size: 1.05rem; font-weight:600; margin-top: 1rem; margin-bottom: 0.5rem;">$1</h4>')
    .replace(/\*\*(.*?)\*\*/g, '<strong style="color: var(--accent-blue); font-weight:600;">$1</strong>')
    .replace(/\*(.*?)\*/g, '<em style="color: var(--text-secondary); font-style:italic;">$1</em>')
    .replace(/_(.*?)_/g, '<em>$1</em>')
    .replace(/`(.*?)`/g, '<code style="background: rgba(255,255,255,0.1); padding: 2px 5px; border-radius: 4px; font-family: monospace; font-size: 0.85em;">$1</code>')
    .replace(/^\s*-\s+(.*$)/gim, '<li style="margin-left: 1.5rem; margin-bottom: 0.25rem;">$1</li>')
    .replace(/---/g, '<hr style="border: 0; border-top: 1px solid var(--glass-border); margin: 1.5rem 0;">')
    .split('\n').map(line => {
      if (line.trim().startsWith('<li') || line.trim().startsWith('<h') || line.trim().startsWith('<hr') || line.trim() === '') {
        return line;
      }
      return `<p style="margin-bottom: 0.75rem; color: var(--text-secondary);">$line</p>`.replace('$line', line);
    }).join('\n');
}

// UI Initialization
document.addEventListener('DOMContentLoaded', () => {
  initUI();
  setupEventListeners();
  executePipeline(); // Run initial pipeline check
});

// Setup Initial UI Renders
function initUI() {
  renderProfiles();
  renderUserVector();
  renderCatalog();
  updateSliderVal();

  // Populate API key input from storage
  const apiKey = getApiKey();
  document.getElementById('geminiApiKeyInput').value = apiKey;
  updateGeminiIndicator(!!apiKey);
}

// Setup all DOM event listeners
function setupEventListeners() {
  // Execute Pipeline triggers
  document.getElementById('runPipelineBtn').addEventListener('click', executePipeline);
  document.getElementById('searchSubmitBtn').addEventListener('click', () => {
    const input = document.getElementById('queryInput').value.trim();
    if (input) {
      currentQuery = input;
      executePipeline();
    }
  });

  // Query presets clicks
  document.querySelectorAll('.preset-btn').forEach(btn => {
    btn.addEventListener('click', (e) => {
      const q = e.target.getAttribute('data-query');
      document.getElementById('queryInput').value = q;
      currentQuery = q;
      executePipeline();
    });
  });

  // Personalization slider change
  const slider = document.getElementById('personalizationWeight');
  slider.addEventListener('input', () => {
    updateSliderVal();
    executePipeline(); // Rerun search dynamically on slider drag
  });

  // Pipeline Step Tabs clicks
  document.querySelectorAll('.pipeline-step').forEach(tab => {
    tab.addEventListener('click', (e) => {
      const step = parseInt(e.currentTarget.getAttribute('data-step'));
      changePipelineTab(step);
    });
  });

  // Settings Modal controls
  const settingsModal = document.getElementById('settingsModal');
  document.getElementById('openSettingsBtn').addEventListener('click', () => {
    settingsModal.style.display = 'flex';
  });
  document.getElementById('closeSettingsBtn').addEventListener('click', () => {
    settingsModal.style.display = 'none';
  });
  document.getElementById('saveSettingsBtn').addEventListener('click', () => {
    const key = document.getElementById('geminiApiKeyInput').value.trim();
    if (key) {
      localStorage.setItem('gemini_api_key', key);
    } else {
      localStorage.removeItem('gemini_api_key');
    }
    updateGeminiIndicator(!!key);
    settingsModal.style.display = 'none';
    executePipeline(); // Rerun with new generator setting
  });
  document.getElementById('clearSettingsBtn').addEventListener('click', () => {
    document.getElementById('geminiApiKeyInput').value = '';
    localStorage.removeItem('gemini_api_key');
    updateGeminiIndicator(false);
    settingsModal.style.display = 'none';
    executePipeline();
  });

  // Close modal when clicking outside contents
  window.addEventListener('click', (e) => {
    if (e.target === settingsModal) {
      settingsModal.style.display = 'none';
    }
  });
}

function updateSliderVal() {
  const slider = document.getElementById('personalizationWeight');
  const valSpan = document.getElementById('sliderVal');
  valSpan.textContent = `${Math.round(slider.value * 100)}%`;
}

function updateGeminiIndicator(isLive) {
  const indicator = document.getElementById('geminiIndicator');
  if (isLive) {
    indicator.textContent = 'Live Mode: Gemini 2.5 Flash';
    indicator.style.color = 'var(--accent-blue)';
    indicator.style.fontWeight = 'bold';
  } else {
    indicator.textContent = 'Local Simulation Mode';
    indicator.style.color = 'var(--text-muted)';
    indicator.style.fontWeight = 'normal';
  }
}

// Render profiles lists
function renderProfiles() {
  const container = document.getElementById('profilesContainer');
  container.innerHTML = '';
  
  profiles.forEach((profile, index) => {
    const card = document.createElement('div');
    card.className = `profile-card ${index === activeProfileIndex ? 'active' : ''}`;
    card.innerHTML = `
      <div class="profile-header">
        <div class="profile-avatar">${profile.avatar}</div>
        <div class="profile-meta">
          <h3>${profile.name}</h3>
          <p>${profile.role}</p>
        </div>
      </div>
      <p class="profile-desc">${profile.interests}</p>
    `;
    card.addEventListener('click', () => {
      if (activeProfileIndex !== index) {
        activeProfileIndex = index;
        renderProfiles();
        renderUserVector();
        renderLikedHistory();
        executePipeline(); // Rerun search for new user context
      }
    });
    container.appendChild(card);
  });
  renderLikedHistory();
}

// Render dynamic Liked/Disliked history list
function renderLikedHistory() {
  const profile = profiles[activeProfileIndex];
  const likedList = document.getElementById('likedHistoryList');
  const dislikedList = document.getElementById('dislikedGenresList');
  
  likedList.innerHTML = '';
  dislikedList.innerHTML = '';
  
  profile.history.liked.forEach(mId => {
    const match = MOVIES.find(movie => movie.id === mId);
    if (match) {
      const badge = document.createElement('span');
      badge.className = 'genre-tag';
      badge.style.borderColor = 'var(--accent-cyan)';
      badge.style.border = '1px solid var(--accent-cyan)';
      badge.style.color = 'var(--accent-cyan)';
      badge.textContent = match.title;
      likedList.appendChild(badge);
    }
  });

  profile.dislikedGenres.forEach(genre => {
    const badge = document.createElement('span');
    badge.className = 'genre-tag';
    badge.style.borderColor = 'var(--accent-pink)';
    badge.style.border = '1px solid var(--accent-pink)';
    badge.style.color = 'var(--accent-pink)';
    badge.textContent = genre;
    dislikedList.appendChild(badge);
  });
}

// Render user preference bars
function renderUserVector() {
  const profile = profiles[activeProfileIndex];
  const container = document.getElementById('userVectorVisualizer');
  container.innerHTML = '';
  
  DIMENSIONS.forEach((dim, idx) => {
    const val = profile.vector[idx];
    const percentage = Math.round(val * 100);
    const barRow = document.createElement('div');
    barRow.className = 'vector-bar-row';
    barRow.innerHTML = `
      <div class="vector-bar-label" title="${dim.name}">${dim.name}</div>
      <div class="vector-bar-track">
        <div class="vector-bar-fill" style="width: ${percentage}%; background-color: ${dim.color};"></div>
      </div>
      <div class="vector-bar-val">${val.toFixed(2)}</div>
    `;
    container.appendChild(barRow);
  });
}

// Render Catalog drawer showing vector properties
function renderCatalog() {
  const grid = document.getElementById('catalogGrid');
  grid.innerHTML = '';

  MOVIES.forEach(m => {
    const item = document.createElement('div');
    item.className = 'catalog-item';

    // Build vector dots
    let dotsHtml = '';
    DIMENSIONS.forEach((dim, idx) => {
      const val = m.vector[idx];
      dotsHtml += `
        <span class="catalog-dot" 
              style="background-color: ${dim.color}; opacity: ${0.2 + val * 0.8};" 
              data-tooltip="${dim.id}: ${val.toFixed(2)}">
        </span>`;
    });

    item.innerHTML = `
      <div class="catalog-item-header">
        <span class="catalog-item-title">${m.title}</span>
        <span style="font-size:0.75rem; color:var(--accent-blue);">${m.rating} ★</span>
      </div>
      <span class="catalog-item-desc" title="${m.synopsis}">${m.synopsis}</span>
      <div class="catalog-item-header" style="margin-top:auto;">
        <span style="font-size:0.7rem; color:var(--text-muted);">${m.genres.join(', ')}</span>
        <div class="catalog-item-vector">${dotsHtml}</div>
      </div>
    `;
    grid.appendChild(item);
  });

  document.getElementById('catalogCounter').textContent = `${MOVIES.length} Movies in Document Store`;
}

// Execute core RAG calculations
async function executePipeline() {
  const profile = profiles[activeProfileIndex];
  const weight = parseFloat(document.getElementById('personalizationWeight').value);
  
  // Update state query
  const queryStr = document.getElementById('queryInput').value.trim();
  if (queryStr) {
    currentQuery = queryStr;
  }

  // 1. Run Search & Reranking
  pipelineResults = runRAGPipeline(currentQuery, profile, weight);

  // Update tabs indicators
  updatePipelineStepStatus();

  // Render active visualization panel
  renderActiveStageVisualizer();

  // 2. Render recommended cards lists
  renderRecommendationCards();

  // 3. Trigger Generation (Live API or Simulated)
  renderGenerativeReasoning();
}

function updatePipelineStepStatus() {
  document.querySelectorAll('.pipeline-step').forEach(tab => {
    tab.className = 'pipeline-step completed';
  });
  const activeTab = document.getElementById(`step${activeStep}-tab`);
  if (activeTab) {
    activeTab.className = 'pipeline-step active';
  }
}

function changePipelineTab(stepNum) {
  activeStep = stepNum;
  updatePipelineStepStatus();
  renderActiveStageVisualizer();
}

// Render workspace content according to selected pipeline tab
function renderActiveStageVisualizer() {
  const container = document.getElementById('visualizationWorkspace');
  container.innerHTML = '';
  
  if (!pipelineResults) return;

  const { rawQueryVector, hybridVector, retrieved } = pipelineResults;
  const profile = profiles[activeProfileIndex];

  switch(activeStep) {
    case 1: // Query Embedding
      container.innerHTML = `
        <div class="fade-in">
          <h3 style="color: var(--accent-blue); margin-bottom: 0.75rem; font-size: 1rem;">Vectorizing Text Input</h3>
          <p style="font-size: 0.8rem; color: var(--text-secondary); margin-bottom: 1.25rem;">
            Analyzing search term matches against semantic dimensions. The system combines the raw vectorized query with the active User Profile vector based on the slider ratio.
          </p>
          <div class="vector-flex">
            <div class="vector-block">
              <div class="vector-title">Raw Query Vector (Input Text)</div>
              <div class="vector-grid-8d">
                ${DIMENSIONS.map((dim, idx) => `
                  <div class="vector-cell" style="border-color: ${dim.color}44">
                    <span class="vector-cell-lbl">${dim.id}</span>
                    <span class="vector-cell-val" style="color: ${dim.color}">${rawQueryVector[idx].toFixed(2)}</span>
                  </div>
                `).join('')}
              </div>
            </div>
            
            <div class="vector-math-bridge">➕</div>

            <div class="vector-block" style="border-color: var(--accent-purple)55;">
              <div class="vector-title" style="color: var(--accent-purple);">User Taste Profile Vector</div>
              <div class="vector-grid-8d">
                ${DIMENSIONS.map((dim, idx) => `
                  <div class="vector-cell" style="border-color: ${dim.color}44">
                    <span class="vector-cell-lbl">${dim.id}</span>
                    <span class="vector-cell-val" style="color: ${dim.color}">${profile.vector[idx].toFixed(2)}</span>
                  </div>
                `).join('')}
              </div>
            </div>

            <div class="vector-math-bridge">➔</div>

            <div class="vector-block" style="border-color: var(--accent-cyan)77; box-shadow: var(--shadow-glow-cyan);">
              <div class="vector-title" style="color: var(--accent-cyan);">Final Hybrid Search Vector</div>
              <div class="vector-grid-8d">
                ${DIMENSIONS.map((dim, idx) => `
                  <div class="vector-cell" style="background: rgba(0, 245, 212, 0.03); border-color: ${dim.color}88">
                    <span class="vector-cell-lbl">${dim.id}</span>
                    <span class="vector-cell-val" style="color: ${dim.color}">${hybridVector[idx].toFixed(2)}</span>
                  </div>
                `).join('')}
              </div>
            </div>
          </div>
        </div>
      `;
      break;

    case 2: // Vector Retrieval
      const topMoviesHTML = pipelineResults.allCandidates.slice(0, 10).map((cand, index) => {
        const m = cand.movie;
        const adjHtml = cand.rerankAdjustments.map(adj => {
          const isPenalty = adj.includes('Penalty');
          return `<div class="adjustment-item ${isPenalty ? 'penalty' : 'boost'}">${adj}</div>`;
        }).join('');

        return `
          <tr>
            <td><strong>#${index + 1}</strong></td>
            <td><strong>${m.title}</strong><br><span style="color: var(--text-muted); font-size: 0.7rem;">${m.genres.join(', ')}</span></td>
            <td><span class="score-badge">${cand.rawScore.toFixed(2)}</span></td>
            <td><div class="adjustment-list">${adjHtml || '<span style="color: var(--text-muted);">None</span>'}</div></td>
            <td><span class="score-badge reranked">${cand.rerankedScore.toFixed(2)}</span></td>
          </tr>
        `;
      }).join('');

      container.innerHTML = `
        <div class="fade-in" style="overflow-x: auto;">
          <h3 style="color: var(--accent-cyan); margin-bottom: 0.75rem; font-size: 1rem;">Retrieval Scoring Table (Top 10 Candidates)</h3>
          <p style="font-size: 0.8rem; color: var(--text-secondary); margin-bottom: 1.25rem;">
            Calculating cosine similarity between the hybrid vector and movie catalog. Reranking factors adjust the raw scores according to user's liked history and genre rules.
          </p>
          <table class="retrieval-table">
            <thead>
              <tr>
                <th>Rank</th>
                <th>Movie Title & Genres</th>
                <th>Raw Similarity</th>
                <th>Profile Adjustments / Reranking Rules</th>
                <th>Reranked Score</th>
              </tr>
            </thead>
            <tbody>
              ${topMoviesHTML}
            </tbody>
          </table>
        </div>
      `;
      break;

    case 3: // Prompt Augmentation
      const promptText = assemblePrompt(currentQuery, profile, retrieved);
      container.innerHTML = `
        <div class="fade-in prompt-container">
          <h3 style="color: var(--accent-purple); font-size: 1rem;">Assembled Context Prompt</h3>
          <p style="font-size: 0.8rem; color: var(--text-secondary);">
            Constructing the raw prompt sent to the LLM. It packs the user's demographic history and active preferences along with retrieved movie descriptions into a structured instruction.
          </p>
          <pre class="prompt-view" id="promptTextOutput">${escapeHtml(promptText)}</pre>
        </div>
      `;
      break;

    case 4: // LLM Generation
      container.innerHTML = `
        <div class="fade-in" style="text-align: center; padding: 2rem 1rem;">
          <div style="font-size: 3rem; margin-bottom: 1rem;">🤖</div>
          <h3 style="color: var(--accent-cyan); font-size: 1.1rem; margin-bottom: 0.5rem;">Generative Explanations Active</h3>
          <p style="font-size: 0.85rem; color: var(--text-secondary); max-width: 500px; margin: 0 auto 1.5rem;">
            The generation component takes the context prompt and produces custom reasoning explanations detailing why each movie fits the user's personality and query request.
          </p>
          <div style="display:inline-block; border: 1px dashed var(--glass-border); padding: 0.75rem 1.5rem; border-radius: var(--border-radius-md); font-size: 0.8rem;">
            <strong>Active Provider:</strong> ${getApiKey() ? '🚀 Live Google Gemini API' : '⚙️ Local Simulation Engine'}
          </div>
        </div>
      `;
      break;
  }
}

// Escape HTML utility helper
function escapeHtml(text) {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}

// Render Movie Recommendation Cards
function renderRecommendationCards() {
  const container = document.getElementById('recommendedCardsDeck');
  container.innerHTML = '';
  
  if (!pipelineResults) return;
  const { retrieved } = pipelineResults;
  const profile = profiles[activeProfileIndex];

  retrieved.slice(0, 3).forEach(cand => {
    const m = cand.movie;
    const card = document.createElement('div');
    card.className = 'rec-card fade-in';
    
    // Check if user has already liked/disliked
    const isLiked = profile.history.liked.includes(m.id);
    const isDisliked = profile.history.disliked.includes(m.id);

    card.innerHTML = `
      <div class="rec-card-header">
        <div>
          <h3 class="rec-card-title">${m.title}</h3>
          <span class="rec-card-meta">${m.year} | Directed by ${m.director}</span>
        </div>
        <span class="score-badge reranked" style="font-size:0.75rem;">Match: ${Math.round(cand.rerankedScore * 100)}%</span>
      </div>
      <p class="rec-card-synopsis">${m.synopsis}</p>
      <div class="feedback-row">
        <span style="font-size:0.7rem; color:var(--text-muted);">${m.genres.join(', ')}</span>
        <div class="feedback-buttons">
          <button class="btn-feedback ${isLiked ? 'liked' : ''}" data-action="like" data-id="${m.id}">
            👍 Like
          </button>
          <button class="btn-feedback ${isDisliked ? 'disliked' : ''}" data-action="dislike" data-id="${m.id}">
            👎 Dislike
          </button>
        </div>
      </div>
    `;

    // Wire-up feedback triggers
    card.querySelectorAll('.btn-feedback').forEach(btn => {
      btn.addEventListener('click', (e) => {
        const action = e.target.getAttribute('data-action');
        const movieId = e.target.getAttribute('data-id');
        handleUserFeedback(movieId, action);
      });
    });

    container.appendChild(card);
  });
}

// Handle User Dynamic Vector Shifting & Feedback Loop
function handleUserFeedback(movieId, action) {
  const profile = profiles[activeProfileIndex];
  const movie = MOVIES.find(m => m.id === movieId);
  if (!movie) return;

  // Toggle feedback state
  if (action === 'like') {
    if (profile.history.liked.includes(movieId)) {
      // Remove like
      profile.history.liked = profile.history.liked.filter(id => id !== movieId);
    } else {
      // Add like, remove dislike if exists
      profile.history.liked.push(movieId);
      profile.history.disliked = profile.history.disliked.filter(id => id !== movieId);
      
      // Vector shift: move profile closer to movie vector
      // profileVector_new = normalize(profileVector_old + 0.15 * movieVector)
      for (let i = 0; i < 8; i++) {
        profile.vector[i] = Math.max(0, profile.vector[i] + 0.15 * movie.vector[i]);
      }
    }
  } else if (action === 'dislike') {
    if (profile.history.disliked.includes(movieId)) {
      // Remove dislike
      profile.history.disliked = profile.history.disliked.filter(id => id !== movieId);
    } else {
      // Add dislike, remove like if exists
      profile.history.disliked.push(movieId);
      profile.history.liked = profile.history.liked.filter(id => id !== movieId);
      
      // Vector shift: move profile away from movie vector
      // profileVector_new = normalize(profileVector_old - 0.15 * movieVector)
      for (let i = 0; i < 8; i++) {
        profile.vector[i] = Math.max(0, profile.vector[i] - 0.15 * movie.vector[i]);
      }
    }
  }

  // Normalize User Vector after adjustments
  const mag = Math.sqrt(profile.vector.reduce((sum, val) => sum + val * val, 0));
  if (mag > 0) {
    profile.vector = profile.vector.map(v => Number((v / mag).toFixed(3)));
  }

  // Refresh UI displays
  renderLikedHistory();
  renderUserVector();
  executePipeline(); // Rerun search pipeline with shifted taste preferences!
}

// Generate Personalized Explanations
async function renderGenerativeReasoning() {
  const outputContainer = document.getElementById('generationOutput');
  const apiKey = getApiKey();
  const profile = profiles[activeProfileIndex];

  if (!pipelineResults) return;
  const { retrieved } = pipelineResults;

  outputContainer.innerHTML = `
    <div style="display:flex; flex-direction:column; align-items:center; gap:0.5rem; justify-content:center; min-height:100px;">
      <div style="width: 24px; height: 24px; border: 2px solid var(--accent-blue); border-top-color: transparent; border-radius: 50%; animation: spin 1s linear infinite;"></div>
      <p style="font-size:0.75rem; color:var(--text-muted); font-style:italic;">Processing model reasoning context...</p>
    </div>
    <style>
      @keyframes spin { to { transform: rotate(360deg); } }
    </style>
  `;

  if (apiKey) {
    // Live Gemini Generation
    try {
      const prompt = assemblePrompt(currentQuery, profile, retrieved);
      const reasoning = await generateRAGRecommendations(apiKey, prompt);
      outputContainer.innerHTML = renderMarkdown(reasoning);
    } catch (err) {
      console.error(err);
      outputContainer.innerHTML = `
        <div style="border:1px dashed var(--accent-pink); padding:1rem; border-radius:var(--border-radius-md); background:rgba(255, 107, 139, 0.05);">
          <strong style="color:var(--accent-pink);">API Generation Error:</strong>
          <p style="font-size:0.8rem; color:var(--text-secondary); margin-top:0.25rem;">${err.message}</p>
          <p style="font-size:0.75rem; color:var(--text-muted); margin-top:0.5rem;">Falling back to local simulator...</p>
        </div>
        <div style="margin-top:1rem;">
          ${renderMarkdown(simulateGenerativeRecommendations(profile, currentQuery, retrieved))}
        </div>
      `;
    }
  } else {
    // Simulator Local Generation
    setTimeout(() => {
      const simulatedText = simulateGenerativeRecommendations(profile, currentQuery, retrieved);
      outputContainer.innerHTML = renderMarkdown(simulatedText);
    }, 450); // Small delay to represent generation computation
  }
}
