/**
 * app.js — Interactive UI Controller for CLIP 3D Explorer (arXiv:2103.00020)
 */

(function () {
  const {
    PAIRS,
    getCanvas,
    createCustomImageEntry,
    createCustomTextPair,
    updatePairCaption,
    computeBatchMetrics,
    evaluateZeroShot
  } = window.VLDataset;

  const STAGES = [
    {
      id: 0,
      short: '0. WIT Batch',
      title: 'Step 0 · Paired Image–Text Batch (N pairs)',
      desc: 'CLIP samples N = 32,768 image–caption pairs from WebImageText (400M pairs). Each image Iᵢ corresponds to its natural language caption Tᵢ along the diagonal.',
      eq: 'Batch = { (I₁, T₁), (I₂, T₂), …, (I_N, T_N) }'
    },
    {
      id: 1,
      short: '1. Dual Encoders',
      title: 'Step 1 · Image Encoder (ViT / ResNet) & Causal Text Transformer',
      desc: 'The Image Encoder extracts visual features I_f while a 12-layer Causal Transformer encodes BPE text tokens from [SOS] up to [EOS].',
      eq: 'I_f = Image_Encoder(I)   |   T_f = Text_Encoder(T)[EOS]'
    },
    {
      id: 2,
      short: '2. L2 Space',
      title: 'Step 2 · Multimodal Projection & L2 Normalization',
      desc: 'Linear projections W_i and W_t map both modalities into the same embedding dimension and L2-normalize them onto a unit sphere.',
      eq: 'I_e = norm(I_f · W_i) ,   T_e = norm(T_f · W_t)'
    },
    {
      id: 3,
      short: '3. N×N Logits',
      title: 'Step 3 · Scaled Pairwise Cosine Similarity Matrix (I_e · T_eᵀ / τ)',
      desc: 'All N² pairwise cosine similarities are scaled by learnable temperature exp(t). Click any 3D bar to inspect positive (diagonal) vs. negative pairs.',
      eq: 'logits = (I_e · T_eᵀ) · exp(t)   ∈ ℝ^{N × N}'
    },
    {
      id: 4,
      short: '4. Sym Softmax',
      title: 'Step 4 · Symmetric Cross-Entropy Contrastive Loss',
      desc: 'CLIP computes Softmax cross-entropy along rows (Image → Text) and columns (Text → Image), pulling matching pairs together and pushing all N² − N negatives apart.',
      eq: 'L_CLIP = ½ [ CrossEntropy(logits, axis=0) + CrossEntropy(logits, axis=1) ]'
    },
    {
      id: 5,
      short: '5. Zero-Shot',
      title: 'Step 5 · Zero-Shot Transfer via Prompt Engineering',
      desc: 'At test time, class labels are wrapped into prompts like "a photo of a {class}." (ensembled across 80 templates). The closest prompt embedding wins—zero fine-tuning!',
      eq: 'P(class k | I) = softmax_k( ⟨I_e, T_prompt(k)⟩ · exp(t) )'
    }
  ];

  const QUIZ = [
    {
      q: '1. How many internet image–text pairs make up CLIP\'s WebImageText (WIT) training dataset?',
      opts: ['1.3 million', '14 million', '400 million', '10 billion'],
      ans: 2,
      exp: 'OpenAI collected 400 million (image, text) pairs from publicly available internet sources (WIT-400M).'
    },
    {
      q: '2. Why does CLIP optimize a contrastive loss instead of predicting exact caption words token-by-token?',
      opts: [
        'Predictive captioning is ~3–4× slower and wastes capacity on exact phrasing rather than visual concepts',
        'Transformers cannot generate text tokens',
        'ImageNet images do not have pixels',
        'Softmax only works on 1D audio'
      ],
      ans: 0,
      exp: 'Predicting which caption pairs with which image is far more data-efficient than generating every word of a caption.'
    },
    {
      q: '3. What is the role of the symmetric cross-entropy loss in CLIP?',
      opts: [
        'It optimizes only image-to-text retrieval',
        'It averages image-to-text Softmax CE (rows) and text-to-image Softmax CE (columns)',
        'It freezes the text encoder weights',
        'It removes L2 normalization'
      ],
      ans: 1,
      exp: 'Both matching directions (image retrieving text and text retrieving image) are trained symmetrically.'
    },
    {
      q: '4. How does CLIP perform zero-shot classification on ImageNet without seeing ImageNet training labels?',
      opts: [
        'By clustering pixels with k-means',
        'By converting class names into natural language prompts (e.g. 80 templates) and scoring cosine similarity',
        'By fine-tuning a 1000-way linear head on ImageNet',
        'By running an object detector first'
      ],
      ans: 1,
      exp: 'CLIP embeds class prompt templates through its text encoder and picks the highest cosine similarity.'
    },
    {
      q: '5. What ImageNet zero-shot Top-1 accuracy did CLIP ViT-L/14@336px achieve?',
      opts: ['59.6%', '63.3%', '68.3%', '76.2%'],
      ans: 3,
      exp: 'ViT-L/14@336px reached 76.2% zero-shot accuracy on ImageNet, matching a fully supervised ResNet-50 while showing far better robustness on ImageNet-R and ObjectNet.'
    }
  ];

  const state = {
    pairs: [...PAIRS],
    activeBatchIndices: [0, 1, 2, 3, 4, 5],
    selectedImg: 0,
    selectedTxt: 0,
    stage: 3,
    backbone: 'ViT-L/14@336px',
    temperature: 12,
    customPrompts: [],
    compareA: 0,
    compareB: 1,
    tourTimer: null,
    metrics: null,
    zeroShot: [],
    quizAnswers: {}
  };

  const canvas3d = document.getElementById('clip-3d-canvas');
  const engine = new window.CLIP3DEngine(canvas3d, {
    onSelectPair: (imgIdx, txtIdx) => {
      state.selectedImg = imgIdx;
      state.selectedTxt = txtIdx;
      recompute();
    },
    onAutoRotateChange: (val) => {
      const btn = document.getElementById('btn-autorotate');
      btn.textContent = `Auto-Orbit: ${val ? 'On' : 'Off'}`;
      btn.classList.toggle('active', val);
    }
  });

  function getBatchPairs() {
    return state.activeBatchIndices.map((idx) => state.pairs[idx]);
  }

  function recompute() {
    const batchPairs = getBatchPairs();
    const canvases = batchPairs.map((p) => getCanvas(p.id));
    state.metrics = computeBatchMetrics(batchPairs, { temperature: state.temperature, bias: -10 });

    const activePair = batchPairs[state.selectedImg] || batchPairs[0];
    const promptList = [...new Set([...state.customPrompts, ...activePair.zeroShotLabels])].slice(0, 6);
    state.zeroShot = evaluateZeroShot(activePair.vec, promptList, { temperature: state.temperature, bias: -10 });

    engine.setData({
      batchPairs,
      canvases,
      metrics: state.metrics,
      zeroShot: state.zeroShot,
      backbone: state.backbone,
      selectedImg: state.selectedImg,
      selectedTxt: state.selectedTxt
    });

    updateBadge();
    updateInspector();
    updateZeroShotPanel();
    renderComparisonSelectors();
    renderComparisonCards();
  }

  function renderPairBar() {
    const bar = document.getElementById('pair-bar');
    bar.innerHTML = '';
    getBatchPairs().forEach((p, idx) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'pair-chip' + (idx === state.selectedImg ? ' active' : '');
      const thumb = document.createElement('canvas');
      thumb.width = 48;
      thumb.height = 48;
      thumb.getContext('2d').drawImage(getCanvas(p.id), 0, 0, 48, 48);

      const meta = document.createElement('div');
      meta.innerHTML = `<span class="pair-chip-title">Pair ${idx + 1}: ${p.title}</span><span class="pair-chip-sub">"${p.shortCaption}"</span>`;
      btn.appendChild(thumb);
      btn.appendChild(meta);
      btn.addEventListener('click', () => {
        state.selectedImg = idx;
        state.selectedTxt = idx;
        renderPairBar();
        recompute();
      });
      bar.appendChild(btn);
    });
  }

  function updateBadge() {
    const isMatch = state.selectedImg === state.selectedTxt;
    document.getElementById('badge-backbone').textContent = state.backbone;
    document.getElementById('badge-pair').textContent = `(I${state.selectedImg + 1}, T${state.selectedTxt + 1}) ${isMatch ? 'Match' : 'Mismatch'}`;
  }

  function updateInspector() {
    const batchPairs = getBatchPairs();
    const imgPair = batchPairs[state.selectedImg];
    const txtPair = batchPairs[state.selectedTxt];
    const i = state.selectedImg;
    const j = state.selectedTxt;
    const isMatch = i === j;

    const badge = document.getElementById('insp-match-badge');
    badge.textContent = isMatch ? 'Positive Pair (i = j)' : 'Negative Pair (i ≠ j)';
    badge.classList.toggle('neg', !isMatch);

    const preview = document.getElementById('insp-img-preview');
    preview.getContext('2d').drawImage(getCanvas(imgPair.id), 0, 0, preview.width, preview.height);

    document.getElementById('insp-title').textContent = `I${i + 1} (${imgPair.title}) × T${j + 1}`;
    document.getElementById('insp-caption').textContent = `"${txtPair.caption}"`;

    const cos = state.metrics.cosine[i][j];
    const i2tP = state.metrics.i2tProbs[i][j];
    const t2iP = state.metrics.t2iProbs[j][i];

    document.getElementById('insp-chips').innerHTML = `
      <span class="m-chip">cos: <strong>${cos.toFixed(3)}</strong></span>
      <span class="m-chip">P(T|I): <strong>${(i2tP * 100).toFixed(1)}%</strong></span>
      <span class="m-chip">P(I|T): <strong>${(t2iP * 100).toFixed(1)}%</strong></span>
    `;

    document.getElementById('insp-tokens').innerHTML = (txtPair.tokens || [])
      .map((tok) => {
        const isSpecial = tok === '[SOS]' || tok === '[EOS]';
        return `<span class="tok-chip${isSpecial ? ' special' : ''}">${tok}</span>`;
      })
      .join('');

    document.getElementById('btn-update-caption').textContent = `↻ Update Active T${j + 1}`;

    drawMatrixHeatmap();
    renderPairBar();
  }

  function drawMatrixHeatmap() {
    const canvas = document.getElementById('matrix-canvas');
    const ctx = canvas.getContext('2d');
    const N = state.metrics.n;
    const cell = canvas.width / N;

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    for (let r = 0; r < N; r++) {
      for (let c = 0; c < N; c++) {
        const val = state.metrics.i2tProbs[r][c];
        const isDiag = r === c;
        const isSel = r === state.selectedImg && c === state.selectedTxt;
        const intensity = Math.min(1, Math.max(0.08, val));
        ctx.fillStyle = isDiag
          ? `rgba(56, 189, 248, ${0.28 + intensity * 0.72})`
          : `rgba(168, 85, 247, ${0.12 + intensity * 0.75})`;
        ctx.fillRect(c * cell + 1, r * cell + 1, cell - 2, cell - 2);

        if (isSel) {
          ctx.strokeStyle = '#facc15';
          ctx.lineWidth = 2.2;
          ctx.strokeRect(c * cell + 1.5, r * cell + 1.5, cell - 3, cell - 3);
        }
      }
    }

    document.getElementById('matrix-stats').innerHTML = `
      <div><strong>Symmetric CE Loss:</strong><br/><code>${state.metrics.clipLoss.toFixed(4)}</code></div>
      <div><strong>Synchronization:</strong><br/>Global All-Gather across devices (O(N²) matrix)</div>
    `;
  }

  function updateZeroShotPanel() {
    const container = document.getElementById('zs-bars');
    container.innerHTML = '';
    const batchPairs = getBatchPairs();
    const activePair = batchPairs[state.selectedImg];

    state.zeroShot.forEach((item, idx) => {
      const pct = (item.clipProb * 100).toFixed(1);
      const row = document.createElement('div');
      row.className = 'pred-item';
      row.innerHTML = `
        <div class="pred-head">
          <span>${idx === 0 ? '★ ' : ''}${item.prompt}</span>
          <strong>${pct}% (cos ${item.cosine.toFixed(2)})</strong>
        </div>
        <div class="pred-track">
          <div class="pred-fill" style="width:${Math.max(3, item.clipProb * 100)}%"></div>
        </div>
      `;
      container.appendChild(row);
    });

    document.getElementById('zs-insight').textContent =
      `CLIP (${state.backbone}) scores I${state.selectedImg + 1} (${activePair.title}) across ${state.zeroShot.length} prompts using Softmax(⟨I, Tₖ⟩/τ)—no task-specific head needed.`;
  }

  function renderComparisonSelectors() {
    const selA = document.getElementById('compare-a');
    const selB = document.getElementById('compare-b');
    const batch = getBatchPairs();
    [selA, selB].forEach((sel, which) => {
      const cur = which === 0 ? state.compareA : state.compareB;
      sel.innerHTML = '';
      batch.forEach((p, idx) => {
        const opt = document.createElement('option');
        opt.value = idx;
        opt.textContent = `Pair ${idx + 1}: ${p.title} ("${p.shortCaption}")`;
        if (idx === cur) opt.selected = true;
        sel.appendChild(opt);
      });
    });
  }

  function renderComparisonCards() {
    const batch = getBatchPairs();
    [
      { id: 'compare-card-a', idx: state.compareA },
      { id: 'compare-card-b', idx: state.compareB }
    ].forEach(({ id, idx }) => {
      const pair = batch[idx] || batch[0];
      const zs = evaluateZeroShot(pair.vec, pair.zeroShotLabels, { temperature: state.temperature, bias: -10 });
      const card = document.getElementById(id);
      card.innerHTML = `
        <div class="pair-preview-row">
          <canvas class="cmp-thumb" width="72" height="72"></canvas>
          <div>
            <h3>${pair.title}</h3>
            <p class="insp-sub">"${pair.caption}"</p>
          </div>
        </div>
        <div class="pred-bars">
          ${zs.slice(0, 4).map((z, k) => `
            <div class="pred-item">
              <div class="pred-head">
                <span>${k === 0 ? '★ ' : ''}${z.prompt}</span>
                <strong>${(z.clipProb * 100).toFixed(1)}%</strong>
              </div>
              <div class="pred-track">
                <div class="pred-fill" style="width:${Math.max(4, z.clipProb * 100)}%"></div>
              </div>
            </div>
          `).join('')}
        </div>
      `;
      const thumb = card.querySelector('.cmp-thumb');
      thumb.getContext('2d').drawImage(getCanvas(pair.id), 0, 0, 72, 72);
    });
  }

  document.getElementById('compare-a').addEventListener('change', (e) => {
    state.compareA = Number(e.target.value);
    renderComparisonCards();
  });
  document.getElementById('compare-b').addEventListener('change', (e) => {
    state.compareB = Number(e.target.value);
    renderComparisonCards();
  });

  function renderStageControls() {
    const pills = document.getElementById('step-pills');
    pills.innerHTML = '';
    STAGES.forEach((s) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'step-pill' + (s.id === state.stage ? ' active' : '');
      btn.textContent = s.short;
      btn.addEventListener('click', () => setStage(s.id));
      pills.appendChild(btn);
    });

    const active = STAGES[state.stage];
    document.getElementById('stage-detail-box').innerHTML = `
      <h4>${active.title}</h4>
      <p>${active.desc}</p>
      <div class="eq-strip">${active.eq}</div>
    `;
  }

  function setStage(idx) {
    state.stage = (idx + STAGES.length) % STAGES.length;
    engine.setStage(state.stage);
    renderStageControls();
  }

  document.getElementById('btn-prev-step').addEventListener('click', () => setStage(state.stage - 1));
  document.getElementById('btn-next-step').addEventListener('click', () => setStage(state.stage + 1));
  document.getElementById('btn-play-tour').addEventListener('click', () => {
    const btn = document.getElementById('btn-play-tour');
    if (state.tourTimer) {
      clearInterval(state.tourTimer);
      state.tourTimer = null;
      btn.textContent = '▶ Auto Tour';
    } else {
      btn.textContent = '❚❚ Pause Tour';
      state.tourTimer = setInterval(() => setStage(state.stage + 1), 3400);
    }
  });

  document.querySelectorAll('.cam-pills .pill[data-cam]').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.cam-pills .pill[data-cam]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      engine.setCameraPreset(btn.dataset.cam);
    });
  });

  document.getElementById('btn-autorotate').addEventListener('click', (e) => {
    const next = !engine.autoRotate;
    engine.setAutoRotate(next);
    e.target.textContent = `Auto-Orbit: ${next ? 'On' : 'Off'}`;
    e.target.classList.toggle('active', next);
  });

  document.getElementById('select-backbone').addEventListener('change', (e) => {
    state.backbone = e.target.value;
    recompute();
  });

  document.getElementById('slider-temp').addEventListener('input', (e) => {
    state.temperature = Number(e.target.value);
    document.getElementById('val-temp').textContent = state.temperature;
    recompute();
  });

  document.getElementById('matrix-canvas').addEventListener('click', (e) => {
    const rect = e.target.getBoundingClientRect();
    const N = state.metrics.n;
    const c = Math.min(N - 1, Math.max(0, Math.floor(((e.clientX - rect.left) / rect.width) * N)));
    const r = Math.min(N - 1, Math.max(0, Math.floor(((e.clientY - rect.top) / rect.height) * N)));
    state.selectedImg = r;
    state.selectedTxt = c;
    recompute();
  });

  function setCustomStatus(msg) {
    document.getElementById('custom-text-status').textContent = msg;
  }

  document.getElementById('custom-text-form').addEventListener('submit', (e) => {
    e.preventDefault();
    const input = document.getElementById('custom-text-input');
    const txt = input.value.trim();
    if (!txt) return;
    const entry = createCustomTextPair(txt);
    state.pairs.unshift(entry);
    state.activeBatchIndices = [0, 1, 2, 3, 4, 5];
    state.selectedImg = 0;
    state.selectedTxt = 0;
    state.customPrompts.unshift(txt);
    state.customPrompts = state.customPrompts.slice(0, 3);
    renderPairBar();
    recompute();
    setCustomStatus(`Generated 3D CLIP Pair I₁/T₁ for "${txt}" (${entry.tokens.length} tokens)`);
  });

  document.getElementById('btn-update-caption').addEventListener('click', () => {
    const input = document.getElementById('custom-text-input');
    const txt = input.value.trim();
    if (!txt) {
      input.focus();
      setCustomStatus('Enter text above first to update the selected Text Tower caption.');
      return;
    }
    const targetIdx = state.activeBatchIndices[state.selectedTxt];
    updatePairCaption(state.pairs[targetIdx], txt);
    renderPairBar();
    recompute();
    setCustomStatus(`Updated T${state.selectedTxt + 1} caption to "${txt}" — Softmax matrix & loss recomputed!`);
  });

  document.getElementById('btn-add-prompt').addEventListener('click', () => {
    const input = document.getElementById('custom-text-input');
    const txt = input.value.trim();
    if (!txt) {
      input.focus();
      setCustomStatus('Enter text above first to add a Zero-Shot candidate prompt.');
      return;
    }
    state.customPrompts.unshift(txt);
    state.customPrompts = state.customPrompts.slice(0, 4);
    recompute();
    setCustomStatus(`Added zero-shot prompt "${txt}" to Stage 5 classifier.`);
  });

  document.querySelectorAll('.quick-chip').forEach((chip) => {
    chip.addEventListener('click', () => {
      const input = document.getElementById('custom-text-input');
      input.value = chip.dataset.text || '';
      input.focus();
      setCustomStatus(`Filled "${input.value}" — click Generate 3D Pair, Update Active T, or + Zero-Shot Prompt.`);
    });
  });

  document.getElementById('upload-input').addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const img = new Image();
    img.onload = () => {
      const entry = createCustomImageEntry(img, file.name);
      state.pairs.unshift(entry);
      state.activeBatchIndices = [0, 1, 2, 3, 4, 5];
      state.selectedImg = 0;
      state.selectedTxt = 0;
      renderPairBar();
      recompute();
    };
    img.src = URL.createObjectURL(file);
  });

  function renderQuiz() {
    const container = document.getElementById('quiz-container');
    container.innerHTML = '';
    QUIZ.forEach((item, qi) => {
      const card = document.createElement('div');
      card.className = 'quiz-card';
      const chosen = state.quizAnswers[qi];

      const qEl = document.createElement('div');
      qEl.className = 'quiz-q';
      qEl.textContent = item.q;
      card.appendChild(qEl);

      const optsEl = document.createElement('div');
      optsEl.className = 'quiz-opts';
      item.opts.forEach((opt, oi) => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'quiz-opt';
        if (chosen !== undefined) {
          if (oi === item.ans) btn.classList.add('correct');
          else if (oi === chosen) btn.classList.add('wrong');
        }
        btn.textContent = opt;
        btn.addEventListener('click', () => {
          state.quizAnswers[qi] = oi;
          renderQuiz();
        });
        optsEl.appendChild(btn);
      });
      card.appendChild(optsEl);

      if (chosen !== undefined) {
        const exp = document.createElement('div');
        exp.className = 'quiz-exp';
        exp.textContent = item.exp;
        card.appendChild(exp);
      }
      container.appendChild(card);
    });

    const score = Object.entries(state.quizAnswers).filter(([qi, ans]) => QUIZ[qi].ans === ans).length;
    document.getElementById('quiz-score').textContent = `Score: ${score} / ${QUIZ.length}`;
  }

  renderPairBar();
  renderStageControls();
  renderQuiz();
  recompute();
  engine.start();
})();
