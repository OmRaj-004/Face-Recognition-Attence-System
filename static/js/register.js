/* Registration page: capture face samples from the live feed. */

(function () {
  'use strict';

  var cfg = window.FA_REGISTER;
  if (!cfg) return;

  var feed = document.getElementById('captureFeed');
  var placeholder = document.getElementById('capturePlaceholder');
  var countLabel = document.getElementById('sampleCount');
  var countInput = document.getElementById('sampleCountInput');
  var progressBar = document.getElementById('sampleBar');
  var captureBtn = document.getElementById('captureBtn');
  var autoBtn = document.getElementById('autoCaptureBtn');
  var cancelBtn = document.getElementById('cancelBtn');
  var userIdInput = document.getElementById('user_id');
  var form = document.getElementById('registerForm');

  var count = 0;
  var autoTimer = null;
  var busy = false;

  feed.src = '/video_feed?t=' + Date.now();

  feed.addEventListener('load', function () {
    feed.classList.add('active');
    placeholder.classList.add('hidden');
  });

  feed.addEventListener('error', function () {
    feed.classList.remove('active');
    placeholder.classList.remove('hidden');
    placeholder.innerHTML =
      '<p class="text-secondary small mb-0">Camera unavailable. ' +
      'Close other apps using it and reload.</p>';
  });

  function updateCount(value) {
    count = value;
    countLabel.textContent = count;
    countInput.value = count;
    var pct = Math.min((count / cfg.targetSamples) * 100, 100);
    progressBar.style.width = pct + '%';

    progressBar.classList.toggle('bg-success', count >= cfg.requiredSamples);
    progressBar.classList.toggle('bg-primary', count < cfg.requiredSamples);
  }

  /* Draw the current frame onto a canvas so we upload a still JPEG
     rather than the annotated MJPEG stream. */
  function grabFrame() {
    return new Promise(function (resolve, reject) {
      var canvas = document.createElement('canvas');
      canvas.width = feed.naturalWidth || 640;
      canvas.height = feed.naturalHeight || 480;

      var ctx = canvas.getContext('2d');
      ctx.drawImage(feed, 0, 0, canvas.width, canvas.height);
      canvas.toBlob(function (blob) {
        if (blob) resolve(blob);
        else reject(new Error('Could not read the frame'));
      }, 'image/jpeg', 0.9);
    });
  }

  function userId() {
    return userIdInput ? userIdInput.value.trim() : '';
  }

  async function capture() {
    if (busy) return;
    if (!userId()) {
      alert('Enter a User ID first, then capture samples.');
      userIdInput.focus();
      return;
    }
    if (count >= cfg.targetSamples) {
      stopAuto();
      return;
    }

    busy = true;
    captureBtn.disabled = true;

    try {
      var blob = await grabFrame();
      var body = new FormData();
      body.append('user_id', userId());
      body.append('image', blob, 'capture.jpg');

      var res = await fetch(cfg.captureUrl, { method: 'POST', body: body });
      var data = await res.json();

      if (data.ok) {
        updateCount(data.count);
        if (data.count >= cfg.targetSamples) stopAuto();
      } else {
        flash(data.error || 'Capture failed');
      }
    } catch (err) {
      flash(err.message);
    } finally {
      busy = false;
      captureBtn.disabled = false;
    }
  }

  function flash(message) {
    var box = document.getElementById('captureMsg');
    if (!box) {
      box = document.createElement('div');
      box.id = 'captureMsg';
      box.className = 'alert alert-warning small mt-3 mb-0';
      captureBtn.parentElement.parentElement.after(box);
    }
    box.textContent = message;
    clearTimeout(box.timer);
    box.timer = setTimeout(function () { box.remove(); }, 4000);
  }

  function startAuto() {
    if (autoTimer) { stopAuto(); return; }
    autoBtn.textContent = 'Stop auto';
    autoBtn.classList.remove('btn-outline-light');
    autoBtn.classList.add('btn-warning');
    // A short delay between frames gives the person time to reposition.
    autoTimer = setInterval(capture, 1200);
    capture();
  }

  function stopAuto() {
    if (!autoTimer) return;
    clearInterval(autoTimer);
    autoTimer = null;
    autoBtn.textContent = 'Auto capture';
    autoBtn.classList.remove('btn-warning');
    autoBtn.classList.add('btn-outline-light');
  }

  captureBtn.addEventListener('click', capture);
  autoBtn.addEventListener('click', startAuto);

  cancelBtn.addEventListener('click', async function () {
    stopAuto();
    if (!userId()) { location.reload(); return; }

    var body = new FormData();
    body.append('user_id', userId());
    await fetch(cfg.cancelUrl, { method: 'POST', body: body });
    location.reload();
  });

  form.addEventListener('submit', function (event) {
    stopAuto();
    if (count < cfg.requiredSamples) {
      event.preventDefault();
      alert('Capture at least ' + cfg.requiredSamples +
            ' samples before saving (currently ' + count + ').');
    }
  });

  updateCount(0);
})();