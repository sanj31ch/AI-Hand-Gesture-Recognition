
import {
  FilesetResolver,
  HandLandmarker
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

const video = document.getElementById("webcam");
const canvas = document.getElementById("overlay");
const ctx = canvas.getContext("2d");
const gestureText = document.getElementById("gesture");
const statusText = document.getElementById("status");
const startButton = document.getElementById("start");
const stopButton = document.getElementById("stop");

let landmarker;
let stream;
let running = false;
let lastVideoTime = -1;
let previousLabels = [];

const fingers = {
  index: [5, 6, 8],
  middle: [9, 10, 12],
  ring: [13, 14, 16],
  pinky: [17, 18, 20]
};

function distance(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function classify(lm) {
  const states = {};

  for (const [name, [mcp, pip, tip]] of Object.entries(fingers)) {
    states[name] =
      distance(lm[tip], lm[0]) >
      distance(lm[pip], lm[0]) * 1.05 &&
      distance(lm[tip], lm[0]) > distance(lm[mcp], lm[0]);
  }

  states.thumb =
    distance(lm[4], lm[17]) > distance(lm[3], lm[17]) &&
    distance(lm[4], lm[17]) > distance(lm[2], lm[17]) * 0.95;

  const four = [
    states.index,
    states.middle,
    states.ring,
    states.pinky
  ];

  if (four.every(Boolean)) {
    return states.thumb ? "Open Hand" : "Unknown";
  }

  if (four.every(x => !x)) {
    if (!states.thumb) return "Fist";

    if (lm[4].y < lm[2].y && lm[4].y < lm[5].y) {
      return "Thumbs Up";
    }

    return "Unknown";
  }

  if (
    states.index &&
    states.middle &&
    !states.ring &&
    !states.pinky
  ) {
    return "Victory";
  }

  return "Unknown";
}

function smooth(label) {
  previousLabels.push(label);

  if (previousLabels.length > 7) {
    previousLabels.shift();
  }

  const counts = {};

  for (const item of previousLabels) {
    counts[item] = (counts[item] || 0) + 1;
  }

  return Object.entries(counts)
    .sort((a, b) => b[1] - a[1])[0][0];
}

async function initialize() {
  statusText.textContent = "Loading AI hand detection model...";

  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
  );

  landmarker = await HandLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath:
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    },
    runningMode: "VIDEO",
    numHands: 2
  });

  statusText.textContent = "AI model ready. Start your camera.";
}

function drawHand(landmarks) {
  const connections = HandLandmarker.HAND_CONNECTIONS;

  ctx.strokeStyle = "#00e676";
  ctx.lineWidth = 3;

  for (const connection of connections) {
    const a = landmarks[connection.start];
    const b = landmarks[connection.end];

    ctx.beginPath();
    ctx.moveTo(a.x * canvas.width, a.y * canvas.height);
    ctx.lineTo(b.x * canvas.width, b.y * canvas.height);
    ctx.stroke();
  }

  ctx.fillStyle = "#ff4081";

  for (const point of landmarks) {
    ctx.beginPath();
    ctx.arc(
      point.x * canvas.width,
      point.y * canvas.height,
      4,
      0,
      Math.PI * 2
    );
    ctx.fill();
  }
}

function detectFrame() {
  if (!running) return;

  if (
    video.readyState >= 2 &&
    video.currentTime !== lastVideoTime
  ) {
    lastVideoTime = video.currentTime;

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const results = landmarker.detectForVideo(
      video,
      performance.now()
    );

    if (results.landmarks.length > 0) {
      const labels = [];

      for (const landmarks of results.landmarks) {
        drawHand(landmarks);
        labels.push(classify(landmarks));
      }

      gestureText.textContent = smooth(labels[0]);
      statusText.textContent = "Hand detected successfully.";
    } else {
      previousLabels = [];
      gestureText.textContent = "No Hand Detected";
      statusText.textContent = "Show your hand in front of the camera.";
    }
  }

  requestAnimationFrame(detectFrame);
}

startButton.addEventListener("click", async () => {
  try {
    if (!landmarker) await initialize();

    stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: "user",
        width: 640,
        height: 480
      },
      audio: false
    });

    video.srcObject = stream;
    await video.play();

    running = true;
    startButton.disabled = true;
    stopButton.disabled = false;

    detectFrame();
  } catch (error) {
    statusText.textContent = "Error: " + error.message;
  }
});

stopButton.addEventListener("click", () => {
  running = false;

  if (stream) {
    stream.getTracks().forEach(track => track.stop());
  }

  video.srcObject = null;
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  gestureText.textContent = "Camera stopped";
  statusText.textContent = "Click Start Camera to try again.";

  startButton.disabled = false;
  stopButton.disabled = true;
});

