import { DocManifold3D } from '/static/js/doc3d.js';

let scene3d = null;

async function init() {
  scene3d = new DocManifold3D(
    document.getElementById('doc3d'),
    (msg) => { document.getElementById('hover3d').textContent = msg; }
  );

  const [m, manifold] = await Promise.all([
    fetch('/api/metrics').then((r) => r.json()),
    fetch('/api/manifold').then((r) => r.json()),
  ]);

  document.getElementById('kpiDocs').textContent = m.total_documents.toLocaleString();
  document.getElementById('kpiAcc').textContent = `${(m.accuracy * 100).toFixed(2)}%`;
  document.getElementById('kpiF1').textContent = m.macro_f1.toFixed(4);
  document.getElementById('kpiVocab').textContent = m.vocab_size.toLocaleString();

  scene3d.renderDocs(manifold);

  const counts = m.class_counts || {};
  new Chart(document.getElementById('catChart'), {
    type: 'bar',
    data: {
      labels: Object.keys(counts),
      datasets: [{ data: Object.values(counts), backgroundColor: ['#34d399', '#f59e0b', '#a78bfa', '#22d3ee', '#f43f5e'], borderRadius: 6 }],
    },
    options: {
      responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } },
      scales: { y: { beginAtZero: true, ticks: { color: '#94a3b8' }, grid: { color: 'rgba(148,163,184,0.1)' } }, x: { ticks: { color: '#94a3b8' }, grid: { display: false } } },
    },
  });

  document.getElementById('clsForm').addEventListener('submit', (e) => {
    e.preventDefault();
    runClassify();
  });
  document.getElementById('sampleSportBtn').addEventListener('click', () => {
    document.getElementById('docText').value = 'The striker scored twice in the second half to clinch the championship semifinal victory at Wembley Stadium before a sellout crowd.';
    runClassify();
  });
  document.getElementById('themeBtn').addEventListener('click', () => {
    const cur = document.documentElement.getAttribute('data-theme');
    document.documentElement.setAttribute('data-theme', cur === 'dark' ? 'light' : 'dark');
  });

  await runClassify();
}

async function runClassify() {
  const text = document.getElementById('docText').value.trim();
  const res = await fetch('/api/classify', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text }),
  }).then((r) => r.json());

  document.getElementById('resBox').innerHTML = `<strong>Predicted Topic: ${res.category.toUpperCase()}</strong> · Confidence ${(res.confidence * 100).toFixed(1)}%`;
  document.getElementById('termChips').innerHTML = (res.top_terms || []).map((t) => `<span class="chip">${t.term} (${t.tfidf.toFixed(2)})</span>`).join('');
}

init();
