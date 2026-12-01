'use strict';

// Runs in the phone's browser: grabs rear-camera frames, shrinks them to
// 640x360 JPEG (1280x720 when the PC asks for it) and streams them to the PC
// over a WebSocket.
//
// Each message is: uint32 LE header length | header JSON | JPEG bytes, where the
// header is {type: "frame", id, t, up?}. `up` is the direction of "up" in camera
// coordinates (x right, y down, z forward), taken from the motion sensor so the
// PC can draw the map the right way up.
//
// Debug mode for automated tests: `&source=frames` replays the image folder the
// PC exposes at /debug/frames instead of opening the camera.

(() => {
  // Frame size, 16:9. The PC asks for larger frames at its highest detail setting.
  const DEFAULT_WIDTH = 640;
  const MAX_WIDTH = 1280;
  // The PC processes every frame in order at roughly 2-4 per second, so a higher
  // rate would only make its queue grow faster.
  const TARGET_FPS = 5;
  const JPEG_QUALITY = 0.8;
  // Frames wait here if the network is slow; skip capture rather than queue.
  const MAX_BUFFERED_BYTES = 1024 * 1024;

  const query = new URLSearchParams(location.search);
  const token = query.get('t') || '';
  const replay = query.get('source') === 'frames';

  const $ = (id) => document.getElementById(id);
  const video = $('video');
  const canvas = document.createElement('canvas');
  canvas.width = DEFAULT_WIDTH;
  canvas.height = (DEFAULT_WIDTH * 9) / 16;
  const context = canvas.getContext('2d', { alpha: false });

  let socket = null;
  let running = false;
  let paused = false;
  let frameId = 0;
  let sent = 0;
  let up = null;
  let wakeLock = null;
  let weakLink = false; // frames have been piling up unsent for a while
  let stalledSince = 0;
  let pc = { worker: 'offline', state: null, keyframes: 0, pending: 0, prefix: 8, capacity: 1024 };

  function setHeadline(text, tone, detail) {
    $('headline-text').textContent = text;
    $('dot').className = `dot ${tone || ''}`;
    $('detail').textContent = detail || '';
  }

  function render() {
    if (!running) return;
    if (!socket || socket.readyState !== WebSocket.OPEN) {
      return setHeadline('Connecting to the PC…', 'busy', 'Keep Phone Mapper open on the PC and stay on the same Wi-Fi.');
    }
    if (paused) return setHeadline('Paused', '', 'Tap Resume to continue.');
    const worker = pc.worker;
    if (worker === 'offline' || worker === 'starting' || worker === 'loading') {
      return setHeadline('The PC is loading the model…', 'busy', 'This takes about a minute the first time.');
    }
    if (worker === 'error') return setHeadline('The PC reported a problem', 'bad', pc.message || '');
    if (worker === 'idle') return setHeadline('Ready', 'ok', 'Press Start scan on the PC.');
    if (pc.state === 'full') return setHeadline('Map is full', 'bad', 'Start a new scan on the PC to continue.');
    if (pc.state === 'initialising' || pc.state === 'skipped' || pc.state === null) {
      return setHeadline(
        `Getting started ${pc.pending}/${pc.prefix}`,
        'busy',
        'Step slowly sideways so the camera sees the room from different positions.',
      );
    }
    if (weakLink) {
      setHeadline('Weak Wi-Fi', 'bad', 'Frames are not reaching the PC. Move closer to the router.');
    } else if (pc.backlog > 15) {
      setHeadline(`Mapping, PC is ${pc.backlog} frames behind`, 'busy', 'Pause for a moment to let the map catch up.');
    } else {
      setHeadline('Mapping', 'ok', '');
    }
    $('stats').textContent = `${pc.keyframes}/${pc.capacity} keyframes`;
  }

  function connect() {
    const scheme = location.protocol === 'https:' ? 'wss' : 'ws';
    socket = new WebSocket(`${scheme}://${location.host}/ws?t=${encodeURIComponent(token)}`);
    socket.binaryType = 'arraybuffer';
    socket.onopen = render;
    socket.onmessage = (event) => {
      if (typeof event.data !== 'string') return;
      let message;
      try {
        message = JSON.parse(event.data);
      } catch {
        return;
      }
      if (message.type === 'status') {
        pc.worker = message.worker;
        pc.message = message.message;
        const wanted = Math.min(MAX_WIDTH, Math.max(320, Number(message.capture) || DEFAULT_WIDTH));
        if (wanted !== canvas.width) {
          canvas.width = wanted;
          canvas.height = Math.round((wanted * 9) / 16);
        }
        if (message.worker !== 'scanning') pc.state = null;
      } else if (message.type === 'result') {
        pc = { ...pc, ...message, worker: 'scanning' };
      }
      render();
    };
    socket.onclose = () => {
      render();
      if (running) setTimeout(connect, 1500);
    };
  }

  // --- orientation -------------------------------------------------------

  function screenAngle() {
    if (screen.orientation && typeof screen.orientation.angle === 'number') return screen.orientation.angle;
    return typeof window.orientation === 'number' ? (window.orientation + 360) % 360 : 0;
  }

  /**
   * Device axes (x right, y towards the top edge, z out of the screen) to camera
   * axes for the rear camera, given how far the screen is rotated.
   */
  function deviceToCamera(vector, angleDegrees) {
    const angle = (angleDegrees * Math.PI) / 180;
    const cos = Math.cos(angle);
    const sin = Math.sin(angle);
    const right = cos * vector[0] - sin * vector[1];
    const upward = sin * vector[0] + cos * vector[1];
    return [right, -upward, -vector[2]];
  }

  function onMotion(event) {
    const g = event.accelerationIncludingGravity;
    if (!g || g.x === null) return;
    // At rest Android reports +9.8 m/s² along the axis pointing away from the ground.
    const length = Math.hypot(g.x, g.y, g.z);
    if (length < 6 || length > 14) return; // phone is being shaken; not a gravity reading
    const camera = deviceToCamera([g.x / length, g.y / length, g.z / length], screenAngle());
    // Low-pass filter so hand tremor does not jitter the estimate.
    up = up ? up.map((value, i) => value * 0.85 + camera[i] * 0.15) : camera;
  }

  function updateOrientation() {
    const portrait = !replay && window.innerHeight > window.innerWidth;
    document.body.classList.toggle('portrait', portrait);
  }

  // --- capture -----------------------------------------------------------

  function pack(header, jpeg) {
    const encoded = new TextEncoder().encode(JSON.stringify(header));
    const message = new Uint8Array(4 + encoded.length + jpeg.byteLength);
    new DataView(message.buffer).setUint32(0, encoded.length, true);
    message.set(encoded, 4);
    message.set(new Uint8Array(jpeg), 4 + encoded.length);
    return message;
  }

  /** Draw `source` so it covers the 16:9 canvas, cropping the overflow evenly. */
  function drawCover(source, width, height) {
    const scale = Math.max(canvas.width / width, canvas.height / height);
    const w = width * scale;
    const h = height * scale;
    context.drawImage(source, (canvas.width - w) / 2, (canvas.height - h) / 2, w, h);
  }

  function canSend() {
    return (
      running && !paused && socket && socket.readyState === WebSocket.OPEN &&
      socket.bufferedAmount < MAX_BUFFERED_BYTES && pc.worker === 'scanning'
    );
  }

  function sendCanvas() {
    return new Promise((resolve) => {
      canvas.toBlob(
        async (blob) => {
          if (blob && socket && socket.readyState === WebSocket.OPEN) {
            const header = { type: 'frame', id: frameId++, t: Date.now() };
            if (up) header.up = up.map((value) => Math.round(value * 1e4) / 1e4);
            socket.send(pack(header, await blob.arrayBuffer()));
            sent += 1;
          }
          resolve();
        },
        'image/jpeg',
        JPEG_QUALITY,
      );
    });
  }

  async function cameraLoop() {
    const interval = 1000 / TARGET_FPS;
    while (running) {
      const started = performance.now();
      const landscape = video.videoWidth >= video.videoHeight;
      // Unsent data piling up means the Wi-Fi link cannot carry the frames.
      const stalled = socket && socket.readyState === WebSocket.OPEN && socket.bufferedAmount >= MAX_BUFFERED_BYTES;
      if (!stalled) stalledSince = 0;
      else if (!stalledSince) stalledSince = started;
      const weak = stalled && started - stalledSince > 2000;
      if (weak !== weakLink) {
        weakLink = weak;
        render();
      }
      if (canSend() && landscape && video.readyState >= 2) {
        drawCover(video, video.videoWidth, video.videoHeight);
        await sendCanvas();
      }
      await new Promise((resolve) => setTimeout(resolve, Math.max(0, interval - (performance.now() - started))));
    }
  }

  async function replayLoop() {
    const base = `/debug/frames`;
    const { count } = await (await fetch(`${base}?t=${encodeURIComponent(token)}`)).json();
    const step = Math.max(1, Number(query.get('step') || 1));
    const interval = 1000 / Number(query.get('fps') || 4);
    up = [0, -1, 0];
    let index = 0;
    while (running && index < count) {
      const started = performance.now();
      if (canSend()) {
        const image = new Image();
        image.src = `${base}/${index}?t=${encodeURIComponent(token)}`;
        await image.decode();
        drawCover(image, image.naturalWidth, image.naturalHeight);
        await sendCanvas();
        index += step;
        $('stats').textContent = `replay ${Math.min(index, count)}/${count}`;
      }
      await new Promise((resolve) => setTimeout(resolve, Math.max(0, interval - (performance.now() - started))));
    }
    document.body.dataset.replay = 'done';
  }

  async function keepAwake() {
    try {
      if ('wakeLock' in navigator) wakeLock = await navigator.wakeLock.request('screen');
    } catch {
      // Not fatal: the user just has to keep the screen on themselves.
    }
  }

  async function start() {
    $('start').disabled = true;
    try {
      if (!replay) {
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
          throw new Error('This browser cannot open the camera here. Open the page in Chrome.');
        }
        const stream = await navigator.mediaDevices.getUserMedia({
          audio: false,
          video: {
            facingMode: { ideal: 'environment' },
            width: { ideal: 1280 },
            height: { ideal: 720 },
            frameRate: { ideal: 30 },
          },
        });
        video.srcObject = stream;
        await video.play();
        window.addEventListener('devicemotion', onMotion);
      }
    } catch (error) {
      $('start').disabled = false;
      const denied = error && (error.name === 'NotAllowedError' || error.name === 'SecurityError');
      $('overlay-text').textContent = denied
        ? 'Camera access was blocked. Allow the camera for this page in the browser\'s site settings, then try again.'
        : `Could not start the camera: ${error.message}`;
      return;
    }
    running = true;
    document.body.classList.add('live');
    $('overlay').classList.add('hidden');
    $('pause').classList.remove('hidden');
    keepAwake();
    connect();
    render();
    (replay ? replayLoop() : cameraLoop()).catch((error) => setHeadline('Capture stopped', 'bad', error.message));
  }

  $('start').addEventListener('click', start);
  $('pause').addEventListener('click', () => {
    paused = !paused;
    $('pause').textContent = paused ? 'Resume' : 'Pause';
    render();
  });
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'visible' && running) keepAwake();
  });
  window.addEventListener('resize', updateOrientation);
  if (screen.orientation) screen.orientation.addEventListener('change', updateOrientation);
  updateOrientation();
  // Exposed for tests.
  window.phoneMapper = { deviceToCamera, start, sentFrames: () => sent };
  if (replay && query.get('autostart') === '1') start();
})();
