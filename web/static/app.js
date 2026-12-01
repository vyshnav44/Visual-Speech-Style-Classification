const MAX_SECONDS = 120;
const form = document.getElementById('form');
const fileInput = document.getElementById('file');
const button = document.getElementById('submit');
const statusEl = document.getElementById('status');
const resultEl = document.getElementById('result');
const labelEl = document.getElementById('label');
const detailEl = document.getElementById('detail');

function setStatus(text, isError) {
  statusEl.textContent = text;
  statusEl.className = isError ? 'error' : '';
}

// Browser-side duration check. Returns null if the browser cannot read it;
// the server checks again either way.
function readDuration(file) {
  return new Promise(resolve => {
    const video = document.createElement('video');
    const url = URL.createObjectURL(file);
    const done = value => { URL.revokeObjectURL(url); resolve(value); };
    video.preload = 'metadata';
    video.onloadedmetadata = () => done(Number.isFinite(video.duration) ? video.duration : null);
    video.onerror = () => done(null);
    video.src = url;
  });
}

function formatWindows(indices) {
  return indices.map(i => `${i * 5}–${i * 5 + 5}s`).join(', ');
}

function showResult(r) {
  resultEl.hidden = false;
  if (r.status === 'predicted') {
    labelEl.textContent = r.classification === 'scripted' ? 'Scripted' : 'Non-scripted';
    detailEl.textContent =
      `Model score for "scripted": ${r.model_probability.toFixed(3)} (threshold ${r.threshold}). ` +
      `Segments used: ${formatWindows(r.selected_windows)}.`;
  } else if (r.status === 'abstained') {
    labelEl.textContent = 'No result';
    detailEl.textContent =
      'The video did not have four usable 5-second segments with a clearly visible face and eyes. ' +
      'Try a longer or clearer recording.';
  } else {
    labelEl.textContent = 'Processing failed';
    detailEl.textContent = `Reason: ${r.reason || 'unknown error'}.`;
  }
}

async function poll(jobId) {
  while (true) {
    await new Promise(r => setTimeout(r, 2000));
    const res = await fetch(`/api/jobs/${jobId}`);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Lost track of the job.');
    if (data.state === 'queued') setStatus('Waiting for another video to finish…');
    if (data.state === 'running') setStatus('Analyzing video. This can take a few minutes…');
    if (data.state === 'done') return data.result;
  }
}

form.addEventListener('submit', async event => {
  event.preventDefault();
  const file = fileInput.files[0];
  if (!file) return;
  resultEl.hidden = true;

  const duration = await readDuration(file);
  if (duration !== null && duration > MAX_SECONDS) {
    setStatus(`Video is ${Math.round(duration)} seconds long. The limit is ${MAX_SECONDS} seconds.`, true);
    return;
  }

  button.disabled = true;
  fileInput.disabled = true;
  try {
    setStatus('Uploading…');
    const body = new FormData();
    body.append('video', file);
    const res = await fetch('/api/predict', { method: 'POST', body });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `Upload failed (${res.status}).`);
    const result = await poll(data.job);
    setStatus('');
    showResult(result);
  } catch (err) {
    setStatus(err.message, true);
  } finally {
    button.disabled = false;
    fileInput.disabled = false;
  }
});

fetch('/api/status').then(r => r.json()).then(s => {
  if (!s.ready) setStatus('Model files are not installed on the server, so videos cannot be analyzed yet.', true);
}).catch(() => {});
