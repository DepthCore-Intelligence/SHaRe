/* A single decoded stereo-result frame contains [left-camera RGB | its SHaRe overlay]. */
(() => {
  'use strict';
  const svg = body => '<svg viewBox="0 0 24 24" aria-hidden="true">' + body + '</svg>';
  const icons = {
    close: svg('<path d="M5 5l14 14M19 5L5 19"/>'),
    play: svg('<path fill="currentColor" stroke="none" d="M6 3.8v16.4a.8.8 0 0 0 1.2.7l13-8.2a.8.8 0 0 0 0-1.4l-13-8.2a.8.8 0 0 0-1.2.7"/>'),
    pause: svg('<path stroke-width="4" stroke-linecap="butt" d="M7.5 4v16m9-16v16"/>'),
    prev: svg('<path d="M5 5v14M19 5 9 12l10 7z"/>'),
    next: svg('<path d="M19 5v14M5 5l10 7-10 7z"/>'),
    zoom: svg('<circle cx="10" cy="10" r="7"/><path d="m15 15 6 6M7 10h6m-3-3v6"/>'),
    reset: svg('<circle cx="10" cy="10" r="7"/><path d="m15 15 6 6M7 10h6"/>'),
    full: svg('<path d="M3 9V4h5m8 0h5v5M3 15v5h5m8 0h5v-5"/>'),
    exit: svg('<path d="M8 3v6H2m20 0h-6V3M2 15h6v6m8 0v-6h6"/>')
  };
  const clamp = (n, lo, hi) => Math.min(hi, Math.max(lo, n));

  window.createGalleryInspector = (dialog, onClose) => {
    dialog.setAttribute('aria-label', 'Compare input and SHaRe reconstruction');
    dialog.innerHTML = `
      <div class="gx-panel">
        <div class="gx-head">
          <em class="gx-kind"></em>
          <div class="gx-name"><strong></strong><small></small></div>
          <button class="gx-close" type="button" aria-label="Close and return to the gallery" title="Close (Esc)" autofocus>${icons.close}</button>
        </div>
        <div class="gx-bed">
          <div class="gx-stage" role="slider" tabindex="0" aria-label="Drag the divider to compare the input with the SHaRe stereo reconstruction" aria-valuemin="0" aria-valuemax="100" aria-valuenow="50">
            <canvas aria-hidden="true"></canvas>
            <div class="gx-line" aria-hidden="true"><span>
              <svg viewBox="0 0 30 22"><path d="M11 5 5 11l6 6M19 5l6 6-6 6"/></svg>
            </span></div>
            <div class="gx-labels" aria-hidden="true"><span>Input</span><span>SHaRe</span></div>
          </div>
          <div class="gx-status" role="status"><span></span><button class="gx-retry" type="button" hidden>Retry</button></div>
        </div>
        <div class="gx-controls">
          <button class="gx-play" type="button"></button>
          <button class="gx-prev" type="button" aria-label="Previous frame" title="Previous frame (←)">${icons.prev}</button>
          <span class="gx-frame" aria-label="Current frame"></span>
          <button class="gx-next" type="button" aria-label="Next frame" title="Next frame (→)">${icons.next}</button>
          <input class="gx-progress" aria-label="Playback position" type="range" step="1" min="0" value="0">
          <button class="gx-rate" type="button"></button>
          <button class="gx-zoom" type="button"></button>
          <button class="gx-full" type="button"></button>
        </div>
      </div>`;
    const q = name => dialog.querySelector('.gx-' + name);
    const panel = q('panel'), stage = q('stage'), line = q('line'), status = q('status');
    const canvas = stage.querySelector('canvas'), ctx = canvas.getContext('2d', {alpha:false});
    const progress = q('progress'), frame = q('frame'), rate = q('rate');
    const [left, right] = q('labels').children;
    const speeds = [1, .5, .25];
    let video, clip, index, initial, speed, split, zoom, cx, cy, drag, resume;
    let raf = 0, pending = null;

    function icon(button, key, label) {
      button.innerHTML = icons[key];
      button.title = label;
      button.setAttribute('aria-label', label);
    }
    function playing() {
      const paused = !video || video.paused;
      icon(q('play'), paused ? 'play' : 'pause', paused ? 'Play' : 'Pause');
    }
    function setSpeed(i) {
      speed = i;
      video.playbackRate = speeds[i];
      rate.textContent = speeds[i] + '×';
      rate.title = 'Change playback speed (' + rate.textContent + ')';
      rate.setAttribute('aria-label', rate.title);
    }
    function setStatus(message, retry = false) {
      status.hidden = !message;
      status.firstElementChild.textContent = message;
      q('retry').hidden = !retry;
    }
    function showFrame(i) {
      index = clamp(i, 0, clip.frames - 1);
      progress.value = index;
      frame.textContent = 'F ' + String(index + 1).padStart(3, '0');
      progress.setAttribute('aria-valuetext', 'Frame ' + (index + 1) + ' of ' + clip.frames);
    }
    // Only the cut changes. Both crops use the same scale, offset and presentation time.
    function paint(src = video) {
      if (!src || (src.readyState != null && (src.readyState < 2 || src.seeking))) return false;
      const w = canvas.width, h = canvas.height, cut = Math.round(w * split);
      const sw = (src.videoWidth || src.naturalWidth) / 2, sh = src.videoHeight || src.naturalHeight;
      if (!sw || !sh) return false;
      const span = sw / zoom, height = sh / zoom, x = cx * sw - span / 2, y = cy * sh - height / 2;
      const dx = span * cut / w;
      if (cut) ctx.drawImage(src, x, y, dx, height, 0, 0, cut, h);
      if (cut < w) ctx.drawImage(src, sw + x + dx, y, span - dx, height, cut, 0, w - cut, h);
      return true;
    }
    function present(time) {
      if (!video || video.seeking || video.readyState < 2) return;
      const i = pending ?? Math.floor(time * clip.fps + .001);
      pending = null;
      if (index !== i) showFrame(i);
      paint();
      if (!status.hidden) setStatus('');
    }
    function follow(v) {
      if (v.requestVideoFrameCallback) {
        v.requestVideoFrameCallback((_, meta) => {
          if (v !== video) return;
          if (!v.paused) present(meta.mediaTime);
          follow(v);
        });
      } else {
        const refresh = () => {
          if (v !== video || v.paused) return;
          present(v.currentTime);
          raf = requestAnimationFrame(refresh);
        };
        v.onplaying = refresh;
        v.onpause = () => { cancelAnimationFrame(raf); playing(); };
      }
    }
    function toggle() {
      if (!video) return;
      if (video.error) return load();
      if (video.paused) video.play().catch(playing);
      else video.pause();
    }
    function seek(i) {
      if (!video || !video.readyState) return;
      video.pause();
      showFrame(i);
      pending = index;
      // Stay inside the requested frame even if an MP4 boundary is rounded down.
      video.currentTime = (index + .2) / clip.fps;
    }
    function setSplit(value) {
      split = clamp(value, 0, 1);
      line.style.left = (split * 100) + '%';
      const pct = Math.round(split * 100);
      stage.setAttribute('aria-valuenow', pct);
      stage.setAttribute('aria-valuetext', pct + '% input, ' + (100 - pct) + '% SHaRe');
      left.hidden = split < .22;
      right.hidden = split > .78;
      paint();
    }
    function pan(x, y) {
      const margin = .5 / zoom;
      cx = clamp(x, margin, 1 - margin);
      cy = clamp(y, margin, 1 - margin);
      paint();
    }
    function setZoom(z) {
      zoom = z;
      stage.classList.toggle('gx-magnified', zoom > 1);
      stage.title = zoom > 1 ? 'Drag to pan. Move the divider to compare.' : 'Drag to compare the input with the reconstruction';
      icon(q('zoom'), zoom > 1 ? 'reset' : 'zoom', zoom > 1 ? 'Reset zoom' : 'Zoom in 2×');
      q('zoom').setAttribute('aria-pressed', String(zoom > 1));
      pan(.5, .5);
    }
    stage.onpointerdown = e => {
      if (!e.isPrimary || e.button !== 0) return;
      const box = stage.getBoundingClientRect(), x = e.clientX - box.left;
      const move = zoom > 1 && Math.abs(x - box.width * split) > 28;
      stage.focus({preventScroll:true});
      stage.setPointerCapture(e.pointerId);
      drag = {id:e.pointerId, x:e.clientX, y:e.clientY, cx, cy, box, move};
      if (!move) setSplit(x / box.width);
    };
    stage.onpointermove = e => {
      if (!drag || e.pointerId !== drag.id) return;
      const {box, x, y, move} = drag;
      if (move) pan(drag.cx - (e.clientX - x) / box.width / zoom,
                    drag.cy - (e.clientY - y) / box.height / zoom);
      else setSplit((e.clientX - box.left) / box.width);
    };
    stage.onlostpointercapture = () => { drag = null; };
    q('zoom').onclick = () => setZoom(zoom > 1 ? 1 : 2);
    q('play').onclick = toggle;
    q('prev').onclick = () => seek(index - 1);
    q('next').onclick = () => seek(index + 1);
    progress.oninput = () => seek(+progress.value);
    rate.onclick = () => setSpeed((speed + 1) % speeds.length);
    q('retry').onclick = () => load();

    const isFull = () => document.fullscreenElement === panel || dialog.classList.contains('gx-max');
    function syncFull() {
      icon(q('full'), isFull() ? 'exit' : 'full', isFull() ? 'Exit fullscreen' : 'Enter fullscreen');
    }
    async function expand() {
      if (document.fullscreenElement === panel) {
        await document.exitFullscreen().catch(() => {});
      } else if (dialog.classList.contains('gx-max')) {
        dialog.classList.remove('gx-max');
      } else {
        try { await panel.requestFullscreen(); }
        catch { if (dialog.open) dialog.classList.add('gx-max'); }
      }
      syncFull();
    }
    q('full').onclick = expand;
    panel.addEventListener('fullscreenchange', syncFull);
    async function close() {
      if (isFull()) await expand();
      if (dialog.open) dialog.close();
    }
    q('close').onclick = close;
    dialog.addEventListener('cancel', e => {
      e.preventDefault();
      if (isFull()) expand();
      else close();
    });
    dialog.addEventListener('click', e => { if (e.target === dialog) close(); });
    dialog.addEventListener('keydown', e => {
      e.stopPropagation();
      if (e.altKey || e.ctrlKey || e.metaKey) return;
      const key = e.key;
      if (key === 'Escape' || key === 'Tab') return;
      if (key === ' ' && !e.target.closest('button')) toggle();
      else if (e.target === stage && ['Home','End','ArrowLeft','ArrowRight','ArrowUp','ArrowDown'].includes(key)) {
        const dx = key === 'ArrowLeft' ? -1 : key === 'ArrowRight' ? 1 : 0;
        const dy = key === 'ArrowUp' ? -1 : key === 'ArrowDown' ? 1 : 0;
        if (zoom > 1 && (e.shiftKey || dy)) pan(cx + dx * .04, cy + dy * .04);
        else setSplit(key === 'Home' ? 0 : key === 'End' ? 1 : split + (dx - dy) * .02);
      } else if (key === 'ArrowLeft' || key === 'ArrowRight') seek(index + (key === 'ArrowLeft' ? -1 : 1));
      else if (key === ',' || key === '.') seek(index + (key === ',' ? -1 : 1));
      else if (key.toLowerCase() === 'f') expand();
      else return;
      e.preventDefault();
    });

    function unload() {
      cancelAnimationFrame(raf);
      if (!video) return;
      const v = video;
      video = null;
      v.onloadedmetadata = v.onerror = v.onloadeddata = v.onseeked = v.onplay = v.onpause = v.onplaying = null;
      v.pause();
      v.removeAttribute('src');
      v.load();
      v.remove();
    }
    function load(preview) {
      unload();
      // Reuse the clicked frame while the full video seeks to the same time.
      setStatus(paint(preview) ? '' : 'Loading frame…');
      const v = video = document.createElement('video');
      v.setAttribute('aria-hidden', 'true');
      v.muted = v.loop = v.playsInline = true;
      v.preload = 'auto';
      panel.append(v);
      setSpeed(0);
      playing();
      v.onloadedmetadata = () => {
        if (initial) v.currentTime = (initial + .2) / clip.fps;
      };
      v.onerror = () => { playing(); setStatus('Could not load this clip. Check the video file.', true); };
      v.onplay = v.onpause = playing;
      v.onloadeddata = v.onseeked = () => present(v.currentTime);
      follow(v);
      v.src = clip.src;
      if (!matchMedia('(prefers-reduced-motion:reduce)').matches) v.play().catch(playing);
    }
    document.addEventListener('visibilitychange', () => {
      if (!dialog.open || !video) return;
      if (document.hidden) { resume = !video.paused; video.pause(); }
      else if (resume) { resume = false; video.play().catch(playing); }
    });
    dialog.addEventListener('close', () => {
      if (dialog.open) return;
      unload();
      dialog.classList.remove('gx-max');
      onClose?.();
    });
    function open(item, startRatio = 0, preview = null) {
      clip = item;
      pending = drag = null;
      resume = false;
      initial = clamp(Math.floor(startRatio * clip.frames), 0, clip.frames - 1);
      dialog.setAttribute('aria-label', clip.title + '. Compare input and SHaRe reconstruction.');
      dialog.style.setProperty('--gx-ratio', clip.width / clip.height);
      q('kind').textContent = clip.group;
      q('name').querySelector('strong').textContent = clip.title;
      q('name').querySelector('small').textContent = clip.dataset + '  ·  Stereo  ·  ' + clip.fps + ' fps';
      canvas.width = clip.width;
      canvas.height = clip.height;
      progress.max = clip.frames - 1;
      showFrame(initial);
      setSplit(.5);
      setZoom(1);
      syncFull();
      if (!dialog.open) dialog.showModal();
      load(preview);
    }
    return {open};
  };
})();
