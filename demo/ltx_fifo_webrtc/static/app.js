const statusEl = document.getElementById('status');
const streamInfo = document.getElementById('streamInfo');
const videoEl = document.getElementById('remoteVideo');
const mjpegEl = document.getElementById('mjpegStream');
const promptEl = document.getElementById('prompt');
const imageInput = document.getElementById('imageFile');
const videoInput = document.getElementById('videoFile');
const imageStatus = document.getElementById('imageStatus');
const videoStatus = document.getElementById('videoStatus');
const imageStrength = document.getElementById('imageStrength');
const videoStrength = document.getElementById('videoStrength');
const imageStrengthValue = document.getElementById('imageStrengthValue');
const videoStrengthValue = document.getElementById('videoStrengthValue');

let pc = null;
let imageId = null;
let videoId = null;
let ICE_SERVERS = [{ urls: ['stun:stun.l.google.com:19302', 'stun:stun1.l.google.com:19302'] }];
let ICE_POLICY = 'all';
let transport = 'webrtc';

function setStatus(text) {
  statusEl.textContent = text;
}

function getMode() {
  const selected = document.querySelector('input[name="mode"]:checked');
  return selected ? selected.value : 't2v';
}

function getTransport() {
  const selected = document.querySelector('input[name="transport"]:checked');
  return selected ? selected.value : 'webrtc';
}

async function waitForIceGatheringComplete(pc) {
  if (pc.iceGatheringState === 'complete') {
    return;
  }
  await new Promise((resolve) => {
    function checkState() {
      if (pc.iceGatheringState === 'complete') {
        pc.removeEventListener('icegatheringstatechange', checkState);
        resolve();
      }
    }
    pc.addEventListener('icegatheringstatechange', checkState);
  });
}

async function connect() {
  transport = getTransport();
  if (transport === 'tcp') {
    if (pc) {
      await disconnect();
    }
    mjpegEl.style.display = 'block';
    videoEl.style.display = 'none';
    mjpegEl.src = `/mjpeg?ts=${Date.now()}`;
    streamInfo.textContent = 'TCP stream (MJPEG)';
    setStatus('Connected (TCP)');
    return;
  }
  if (pc) {
    return;
  }
  setStatus('Connecting…');
  const rtcConfig = { iceServers: ICE_SERVERS };
  if (ICE_POLICY) {
    rtcConfig.iceTransportPolicy = ICE_POLICY;
  }
  pc = new RTCPeerConnection(rtcConfig);
  pc.addTransceiver('video', { direction: 'recvonly' });

  pc.onconnectionstatechange = () => {
    setStatus(`WebRTC: ${pc.connectionState}`);
  };
  pc.oniceconnectionstatechange = () => {
    if (pc.iceConnectionState === 'failed' || pc.iceConnectionState === 'disconnected') {
      streamInfo.textContent = `ICE: ${pc.iceConnectionState}`;
    }
  };

  pc.ontrack = (event) => {
    if (event.track.kind === 'video') {
      videoEl.srcObject = event.streams[0];
      streamInfo.textContent = 'Live stream';
    }
  };

  const offer = await pc.createOffer();
  await pc.setLocalDescription(offer);
  await waitForIceGatheringComplete(pc);

  const response = await fetch('/offer', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ sdp: pc.localDescription.sdp, type: pc.localDescription.type }),
  });
  const answer = await response.json();
  await pc.setRemoteDescription(answer);
  setStatus('Connected');
}

async function loadIceServers() {
  try {
    const response = await fetch('/config');
    if (!response.ok) {
      return;
    }
    const data = await response.json();
    if (data && Array.isArray(data.iceServers) && data.iceServers.length > 0) {
      ICE_SERVERS = data.iceServers;
    }
    if (data && typeof data.iceTransportPolicy === 'string') {
      ICE_POLICY = data.iceTransportPolicy;
    }
  } catch (_err) {
    // keep defaults
  }
}

async function disconnect() {
  if (!pc) {
    if (mjpegEl) {
      mjpegEl.src = '';
      mjpegEl.style.display = 'none';
      videoEl.style.display = 'block';
      streamInfo.textContent = 'Awaiting stream…';
      setStatus('Disconnected');
    }
    return;
  }
  pc.getSenders().forEach((sender) => sender.track && sender.track.stop());
  pc.close();
  pc = null;
  videoEl.srcObject = null;
  mjpegEl.src = '';
  mjpegEl.style.display = 'none';
  videoEl.style.display = 'block';
  streamInfo.textContent = 'Awaiting stream…';
  setStatus('Disconnected');
}

async function upload(kind, fileInput, statusEl) {
  const file = fileInput.files[0];
  if (!file) {
    statusEl.textContent = 'Select a file first';
    return null;
  }
  statusEl.textContent = 'Uploading…';
  const form = new FormData();
  form.append('file', file);
  form.append('kind', kind);
  const response = await fetch('/upload', { method: 'POST', body: form });
  const data = await response.json();
  if (data.error) {
    statusEl.textContent = data.error;
    return null;
  }
  statusEl.textContent = `Uploaded: ${file.name}`;
  return data.id;
}

async function applyPrompt(reset = false) {
  setStatus(reset ? 'Resetting stream…' : 'Applying prompt…');
  const payload = {
    prompt: promptEl.value,
    mode: getMode(),
    image_id: imageId,
    video_id: videoId,
    image_strength: parseFloat(imageStrength.value),
    video_strength: parseFloat(videoStrength.value),
    reset,
  };
  try {
    const response = await fetch('/control', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!response.ok) {
      const text = await response.text();
      setStatus(`Control failed (${response.status}): ${text}`);
      return;
    }
    const data = await response.json().catch(() => ({}));
    if (data && data.error) {
      setStatus(`Control error: ${data.error}`);
      return;
    }
    setStatus(reset ? 'Stream reset' : 'Prompt applied');
  } catch (err) {
    setStatus(`Control error: ${err?.message || err}`);
  }
}

imageStrength.addEventListener('input', () => {
  imageStrengthValue.textContent = imageStrength.value;
});

videoStrength.addEventListener('input', () => {
  videoStrengthValue.textContent = videoStrength.value;
});

document.getElementById('connect').addEventListener('click', connect);
document.getElementById('disconnect').addEventListener('click', disconnect);

document.querySelectorAll('input[name="transport"]').forEach((input) => {
  input.addEventListener('change', () => {
    transport = getTransport();
    const connectBtn = document.getElementById('connect');
    connectBtn.textContent = transport === 'tcp' ? 'Connect TCP' : 'Connect WebRTC';
  });
});

document.getElementById('uploadImage').addEventListener('click', async () => {
  imageId = await upload('image', imageInput, imageStatus);
});

document.getElementById('uploadVideo').addEventListener('click', async () => {
  videoId = await upload('video', videoInput, videoStatus);
});

document.getElementById('applyPrompt').addEventListener('click', async () => {
  await applyPrompt(false);
});

document.getElementById('resetStream').addEventListener('click', async () => {
  await applyPrompt(true);
});

loadIceServers();
