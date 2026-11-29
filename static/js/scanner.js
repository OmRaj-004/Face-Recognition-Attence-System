/* Live scanner page: MJPEG feed + status polling. */

(function () {
  'use strict';

  var feed = document.getElementById('videoFeed');
  var placeholder = document.getElementById('videoPlaceholder');
  var statusPill = document.getElementById('cameraStatus');
  var fpsBadge = document.getElementById('fpsBadge');
  var lastEvent = document.getElementById('lastEvent');

  if (!feed) return;

  var pollTimer = null;
  var lastEventStamp = null;
  var retryDelay = 3000;
  var retryTimer = null;
  var cameraMissing = false;

  // The stream ends silently when the camera is released or the server
  // restarts, so reconnecting keeps the page useful without a refresh.
  function connect() {
    cameraMissing = false;
    retryDelay = 3000;
    feed.src = '/video_feed?t=' + Date.now();
  }

  function showPlaceholder(html) {
    if (!placeholder) return;
    placeholder.innerHTML = html;
    placeholder.classList.remove('hidden');
    feed.classList.remove('active');
  }

  feed.addEventListener('load', function () {
    feed.classList.add('active');
    if (placeholder) placeholder.classList.add('hidden');
    setStatus('live', 'Live');
  });

  feed.addEventListener('error', function () {
    // The server returns 503 when no camera can be opened. Retrying on a
    // timer would just fill the console with failures, so stop and tell the
    // operator what to do instead.
    fetch('/api/status', { headers: { 'X-Requested-With': 'fetch' } })
      .then(function (r) { return r.ok ? r.json() : null; })
      .then(function (data) {
        if (data && data.camera && data.camera.error) {
          cameraMissing = true;
          setStatus('error', 'No camera');
          // The server message already explains the problem, so do not
          // repeat it in a heading.
          showPlaceholder(
            '<p class="text-danger small mb-0">' +
            (data.camera.error ||
             'No webcam detected. Close other apps using the camera, then press Start.') +
            '</p>'
          );
          return;
        }
        scheduleReconnect();
      })
      .catch(function () { scheduleReconnect(); });
  });

  function scheduleReconnect() {
    setStatus('error', 'No signal');
    clearTimeout(retryTimer);
    // Exponential backoff, capped, so a stopped camera does not spin the CPU.
    retryTimer = setTimeout(function () {
      if (!cameraMissing) connect();
    }, retryDelay);
    retryDelay = Math.min(retryDelay * 2, 30000);
  }

  function setStatus(kind, text) {
    if (!statusPill) return;
    statusPill.className = 'status-pill status-' + kind;
    statusPill.textContent = text;
  }

  function poll() {
    fetch('/api/status', { headers: { 'X-Requested-With': 'fetch' } })
      .then(function (r) { return r.ok ? r.json() : null; })
      .then(function (data) {
        if (!data) return;

        setText('statMarked', data.marked_today);
        setText('statRate', data.attendance_rate + '%');
        setText('statUsers', data.registered_users);
        if (fpsBadge) fpsBadge.textContent = (data.camera.fps || 0) + ' fps';

        if (data.camera.error) {
          setStatus('error', data.camera.error.slice(0, 28));
        } else if (data.camera.running) {
          setStatus('live', 'Live');
        }

        renderEvent(data.camera.last_recognition);
      })
      .catch(function () { /* transient; next poll retries */ });
  }

  function setText(id, value) {
    var el = document.getElementById(id);
    if (el) el.textContent = value;
  }

  function renderEvent(event) {
    if (!lastEvent || !event) return;

    // Render each event once rather than on every poll.
    var stamp = event.user_id + '@' + event.time;
    if (stamp === lastEventStamp) return;
    lastEventStamp = stamp;

    var ok = /marked/i.test(event.result || '');
    var duplicate = /already/i.test(event.result || '');
    var kind = ok ? 'success' : (duplicate ? 'duplicate' : 'error');
    var initials = (event.name || '?').split(' ').map(function (part) {
      return part.charAt(0);
    }).join('').slice(0, 2).toUpperCase();

    lastEvent.innerHTML =
      '<div class="event-row">' +
        '<div class="event-badge event-' + kind + '">' + escapeHtml(initials) + '</div>' +
        '<div class="flex-grow-1">' +
          '<div class="fw-semibold">' + escapeHtml(event.name || event.user_id) + '</div>' +
          '<div class="text-secondary small">' + escapeHtml(event.result || '') + '</div>' +
        '</div>' +
        '<div class="text-secondary small font-monospace">' + escapeHtml(event.time) + '</div>' +
      '</div>';
  }

  function escapeHtml(value) {
    var div = document.createElement('div');
    div.textContent = value == null ? '' : value;
    return div.innerHTML;
  }

  var startBtn = document.getElementById('startBtn');
  var stopBtn = document.getElementById('stopBtn');

  if (startBtn) {
    startBtn.addEventListener('click', function () {
      fetch('/camera/start', { method: 'POST' })
        .then(connect)
        .catch(function () { /* handled by the feed error handler */ });
    });
  }

  if (stopBtn) {
    stopBtn.addEventListener('click', function () {
      fetch('/camera/stop', { method: 'POST' }).then(function () {
        clearTimeout(retryTimer);
        cameraMissing = true;              // stop the reconnect loop
        feed.removeAttribute('src');       // stop the browser downloading
        showPlaceholder(
          '<p class="text-secondary small mb-1">Camera stopped.</p>' +
          '<p class="text-secondary small mb-0">Press Start to resume.</p>'
        );
        setStatus('idle', 'Stopped');
      });
    });
  }

  document.addEventListener('visibilitychange', function () {
    // Free the camera while the tab is hidden.
    if (document.hidden && !pollTimer) return;
    if (!document.hidden && !pollTimer) poll();
  });

  window.addEventListener('beforeunload', function () {
    if (pollTimer) clearInterval(pollTimer);
  });

  if (window.FA && window.FA.isAuthenticated) {
    connect();
    poll();
    pollTimer = setInterval(poll, 2000);
  } else {
    setStatus('idle', 'Sign in for live feed');
  }
})();