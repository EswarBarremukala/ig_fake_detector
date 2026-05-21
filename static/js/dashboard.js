const input = document.getElementById('usernameInput');
const clearBtn = document.getElementById('clearBtn');
const analyzeBtn = document.getElementById('analyzeBtn');
const btnText = document.getElementById('btnText');
const btnIcon = document.getElementById('btnIcon');

input.addEventListener('input', () => {
  clearBtn.style.display = input.value ? 'block' : 'none';
});
input.addEventListener('keydown', e => { if (e.key === 'Enter') analyze(); });

function clearInput() {
  input.value = '';
  clearBtn.style.display = 'none';
  input.focus();
}

document.querySelectorAll('.tab').forEach(tab => {
  tab.addEventListener('click', function () {
    document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
    document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
    this.classList.add('active');
    document.getElementById('tab-' + this.dataset.tab).classList.add('active');
  });
});

function setLoading(on) {
  analyzeBtn.disabled = on;
  btnText.textContent = on ? 'Analyzing…' : 'Analyze';
  btnIcon.style.display = on ? 'none' : 'block';
  if (on) {
    const sp = document.createElement('span');
    sp.className = 'spinner';
    sp.id = 'btnSpinner';
    analyzeBtn.insertBefore(sp, analyzeBtn.firstChild);
  } else {
    const sp = document.getElementById('btnSpinner');
    if (sp) sp.remove();
  }
}

async function analyze() {
  const username = input.value.trim().replace(/^@/, '');
  if (!username) { input.focus(); return; }

  setLoading(true);
  document.getElementById('emptyState').classList.add('hidden');
  document.getElementById('resultsSection').classList.add('hidden');

  try {
    const res = await fetch('/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ username })
    });
    const data = await res.json();
    if (data.error) { alert('Error: ' + data.error); return; }
    render(data);
  } catch (e) {
    alert('Network error: ' + e.message);
  } finally {
    setLoading(false);
  }
}

function render(d) {
  // Verdict card class
  const verdictCard = document.getElementById('verdictCard');
  const classMap = { SAFE: 'vc-safe', UNCERTAIN: 'vc-uncertain', SUSPICIOUS: 'vc-suspicious', FAKE: 'vc-fake' };
  verdictCard.className = 'verdict-card ' + (classMap[d.verdict] || 'vc-fake');

  document.getElementById('vUsername').textContent = d.username;
  document.getElementById('verdictLabel').textContent = d.verdict_label;
  document.getElementById('verdictReason').textContent = d.verdict_reason;
  document.getElementById('svmVal').textContent  = d.svm_prob + '%';
  document.getElementById('knnVal').textContent  = d.knn_prob + '%';
  document.getElementById('ensVal').textContent  = d.ensemble_prob + '%';

  // Animate score arc
  const score = d.ensemble_prob;
  const arc = document.getElementById('scoreArc');
  const circ = 314.16;
  arc.style.strokeDashoffset = circ - (circ * score / 100);
  arc.style.transition = 'stroke-dashoffset 1s ease';
  document.getElementById('scoreNum').textContent = score;

  // Navbar pills
  document.getElementById('navStats').style.display = 'flex';
  document.getElementById('navSvm').textContent = d.svm_prob + '%';
  document.getElementById('navKnn').textContent = d.knn_prob + '%';
  document.getElementById('navEns').textContent = d.ensemble_prob + '%';

  // Stats strip
  const ms = d.model_stats;
  document.getElementById('svmAcc').textContent = ms.svm_accuracy;
  document.getElementById('svmAuc').textContent = ms.svm_auc;
  document.getElementById('knnAcc').textContent = ms.knn_accuracy;
  document.getElementById('knnAuc').textContent = ms.knn_auc;
  document.getElementById('dsSize').textContent = ms.dataset_size.toLocaleString();

  // Attributes grid
  const attrGrid = document.getElementById('attrGrid');
  attrGrid.innerHTML = '';
  for (const [k, v] of Object.entries(d.attributes)) {
    const isLong = String(v).length > 18;
    attrGrid.innerHTML += `
      <div class="attr-card">
        <div class="attr-key">${k}</div>
        <div class="attr-val ${isLong ? 'sm' : ''}">${v}</div>
      </div>`;
  }

  // Signals
  const signalsList = document.getElementById('signalsList');
  signalsList.innerHTML = '';
  d.signals.forEach(s => {
    const levelClass = 'sig-' + s.level;
    const badge = s.weight > 0 ? `<span class="sig-badge">+${s.weight} pts</span>`
                : s.weight < 0 ? `<span class="sig-badge">${s.weight} pts</span>` : '';
    signalsList.innerHTML += `
      <div class="signal-item ${levelClass}">
        <div class="sig-dot"></div>
        <div class="sig-body">
          <div class="sig-cat">${s.category}</div>
          <div class="sig-msg">${s.message}</div>
        </div>
        ${badge}
      </div>`;
  });

  // How it works
  const howSteps = document.getElementById('howSteps');
  howSteps.innerHTML = '';
  d.how_it_works.forEach(h => {
    howSteps.innerHTML += `
      <div class="how-step">
        <div class="step-num">${h.step}</div>
        <div>
          <div class="step-title">${h.title}</div>
          <div class="step-desc">${h.desc}</div>
        </div>
      </div>`;
  });

  document.getElementById('resultsSection').classList.remove('hidden');

  // Reset to first tab
  document.querySelectorAll('.tab').forEach((t, i) => t.classList.toggle('active', i === 0));
  document.querySelectorAll('.tab-panel').forEach((p, i) => p.classList.toggle('active', i === 0));

  setTimeout(() => {
    document.getElementById('resultsSection').scrollIntoView({ behavior: 'smooth', block: 'start' });
  }, 100);
}
