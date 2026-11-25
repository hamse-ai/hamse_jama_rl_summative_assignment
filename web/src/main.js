import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import './style.css';

const mount = document.querySelector('#scene');
const scene = new THREE.Scene();
scene.fog = new THREE.Fog('#10191f', 18, 42);
const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 100);
camera.position.set(9, 10, 14);
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.setSize(mount.clientWidth, mount.clientHeight);
mount.appendChild(renderer.domElement);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.target.set(0, 0, 0);
controls.maxPolarAngle = Math.PI * 0.48;
scene.add(new THREE.HemisphereLight('#d8f4ef', '#18252a', 2.1));
const keyLight = new THREE.DirectionalLight('#b7ffe9', 3.2);
keyLight.position.set(5, 11, 6);
keyLight.castShadow = true;
scene.add(keyLight);

const facilityPoints = [new THREE.Vector3(0, 0, 0), new THREE.Vector3(5, 0, 0),
  new THREE.Vector3(-2.5, 0, -4.4), new THREE.Vector3(-2.5, 0, 4.4)];
const colors = { high: '#f17f6c', moderate: '#efc46c', low: '#70b9e8' };
const hospitals = [];
const hospitalLabels = [];
const ambulances = [];
const patients = new Map();
const labelElements = [];
const material = (color, roughness = 0.55) => new THREE.MeshStandardMaterial({ color, roughness, metalness: 0.06 });
const ground = new THREE.Mesh(new THREE.CircleGeometry(10, 80), material('#152329'));
ground.rotation.x = -Math.PI / 2;
ground.position.y = -0.15;
ground.receiveShadow = true;
scene.add(ground);
const grid = new THREE.GridHelper(20, 20, '#34444a', '#26363c');
grid.position.y = -0.13;
scene.add(grid);

function addRoad(a, b, bend = 0) {
  const mid = a.clone().lerp(b, 0.5);
  mid.x += bend;
  mid.y += 0.02;
  const curve = new THREE.QuadraticBezierCurve3(a.clone().setY(0.02), mid, b.clone().setY(0.02));
  const line = new THREE.Mesh(new THREE.TubeGeometry(curve, 48, 0.055, 6, false), material('#42565b'));
  scene.add(line);
  const stripe = new THREE.Mesh(new THREE.TubeGeometry(curve, 48, 0.012, 5, false), material('#829795'));
  stripe.position.y = 0.025;
  scene.add(stripe);
}

function addLabel(text, point) {
  const element = document.createElement('div');
  element.className = 'facility-label';
  element.textContent = text;
  document.querySelector('#facility-labels').appendChild(element);
  labelElements.push({ element, point: point.clone().add(new THREE.Vector3(0, 1.35, 0)) });
  return element;
}

const source = new THREE.Group();
const sourceBase = new THREE.Mesh(new THREE.CylinderGeometry(0.72, 0.88, 0.35, 6), material('#36bba0'));
sourceBase.position.y = 0.05;
sourceBase.castShadow = true;
source.add(sourceBase);
const sourceTower = new THREE.Mesh(new THREE.BoxGeometry(0.78, 1.05, 0.72), material('#d8eee8'));
sourceTower.position.y = 0.72;
sourceTower.castShadow = true;
source.add(sourceTower);
const cross = new THREE.Mesh(new THREE.BoxGeometry(0.12, 0.5, 0.12), material('#36bba0'));
cross.position.set(0, 0.76, 0.38);
source.add(cross);
scene.add(source);
addLabel('DISTRICT REFERRAL FACILITY', facilityPoints[0]);

for (let i = 0; i < 3; i++) {
  const group = new THREE.Group();
  const body = new THREE.Mesh(new THREE.BoxGeometry(1.25, 0.82, 1.05), material(['#68c6b0', '#78b9d3', '#b1a0dd'][i]));
  body.position.y = 0.47;
  body.castShadow = true;
  group.add(body);
  const roof = new THREE.Mesh(new THREE.BoxGeometry(1.38, 0.14, 1.18), material('#d9e5e4'));
  roof.position.y = 0.96;
  group.add(roof);
  const sign = new THREE.Mesh(new THREE.BoxGeometry(0.13, 0.42, 0.08), material('#eff8f4'));
  sign.position.set(0, 0.5, 0.56);
  group.add(sign);
  group.position.copy(facilityPoints[i + 1]);
  scene.add(group);
  hospitals.push({ group, body, index: i });
  addRoad(facilityPoints[0], facilityPoints[i + 1], i === 0 ? 0 : i === 1 ? -0.8 : 0.8);
  hospitalLabels.push(addLabel(`HOSPITAL ${i + 1} · 0 BEDS`, facilityPoints[i + 1]));
}

for (let i = 0; i < 2; i++) {
  const vehicle = new THREE.Group();
  const shell = new THREE.Mesh(new THREE.BoxGeometry(0.58, 0.36, 0.34), material('#f0f5ef'));
  shell.position.y = 0.27;
  shell.castShadow = true;
  vehicle.add(shell);
  const stripe = new THREE.Mesh(new THREE.BoxGeometry(0.59, 0.07, 0.35), material('#39c8a9'));
  stripe.position.y = 0.24;
  vehicle.add(stripe);
  const beacon = new THREE.Mesh(new THREE.SphereGeometry(0.075, 12, 10), material('#ff8677'));
  beacon.position.set(0, 0.51, 0);
  vehicle.add(beacon);
  for (const x of [-0.19, 0.19]) for (const z of [-0.18, 0.18]) {
    const wheel = new THREE.Mesh(new THREE.CylinderGeometry(0.075, 0.075, 0.055, 10), material('#172127'));
    wheel.rotation.z = Math.PI / 2;
    wheel.position.set(x, 0.11, z);
    vehicle.add(wheel);
  }
  scene.add(vehicle);
  ambulances.push(vehicle);
}

const resizeObserver = new ResizeObserver(() => {
  const width = mount.clientWidth;
  const height = mount.clientHeight;
  camera.aspect = width / height;
  camera.updateProjectionMatrix();
  renderer.setSize(width, height);
});
resizeObserver.observe(mount);

function patientColor(urgency) {
  return urgency === 3 ? colors.high : urgency === 2 ? colors.moderate : colors.low;
}

function updateScene(data) {
  const state = data.state;
  document.querySelector('#clock').textContent = `${String(Math.floor(state.step * 15 / 60)).padStart(2, '0')}:${String((state.step * 15) % 60).padStart(2, '0')}`;
  document.querySelector('#policy-name').textContent = `${data.scenario.replaceAll('_', ' ')} · ${data.policy.replaceAll('_', ' ')}`;
  document.querySelector('#waiting').textContent = state.patients.filter(p => p.status === 'waiting').length;
  document.querySelector('#overflow').textContent = state.patients.filter(p => p.status === 'overflow').length;
  document.querySelector('#completed').textContent = state.completed;
  document.querySelector('#reward').textContent = Number(data.reward).toFixed(2);
  const actionText = data.action === 0 ? 'Wait for the next simulation interval' : (() => {
    const index = data.action - 1;
    const patient = Math.floor(index / 6) + 1;
    const hospital = Math.floor((index % 6) / 2) + 1;
    const ambulance = index % 2 + 1;
    return `Referral slot ${patient} → Hospital ${hospital} · Ambulance ${ambulance}`;
  })();
  document.querySelector('#action-readout').textContent = actionText;

  const ids = new Set(state.patients.map(patient => patient.id));
  for (const [id, marker] of patients) {
    if (!ids.has(id)) {
      scene.remove(marker.mesh);
      patients.delete(id);
    }
  }
  state.patients.forEach((patient, position) => {
    let marker = patients.get(patient.id);
    if (!marker) {
      const mesh = new THREE.Mesh(new THREE.SphereGeometry(0.19, 18, 14), material(patientColor(patient.urgency), 0.35));
      mesh.castShadow = true;
      scene.add(mesh);
      marker = { mesh };
      patients.set(patient.id, marker);
    }
    marker.mesh.material.color.set(patientColor(patient.urgency));
    if (patient.status === 'transit' && patient.ambulance >= 0) {
      const ambulance = state.ambulances[patient.ambulance];
      const from = facilityPoints[0];
      const to = facilityPoints[patient.hospital + 1];
      const ratio = ambulance.phase === 'outbound'
        ? Math.min(ambulance.route_elapsed / Math.max(ambulance.route_duration, 1), 1)
        : 1;
      marker.mesh.position.copy(from.clone().lerp(to, ratio)).add(new THREE.Vector3(0, 0.5, 0));
    } else {
      const spread = position % 5;
      marker.mesh.position.set(-0.95 + spread * 0.22, 0.32, 0.85 + Math.floor(position / 5) * 0.32);
    }
  });

  state.hospitals.forEach((hospital, index) => {
    const ratio = hospital.effective_capacity ? hospital.occupied / hospital.effective_capacity : 1;
    hospitals[index].body.material.color.set(ratio >= 0.9 ? '#db846f' : ['#68c6b0', '#78b9d3', '#b1a0dd'][index]);
    hospitals[index].group.scale.y = 0.9 + Math.min(ratio, 1) * 0.28;
    hospitalLabels[index].textContent = `HOSPITAL ${index + 1} · ${hospital.occupied + hospital.reserved}/${hospital.effective_capacity} BEDS`;
  });

  state.ambulances.forEach((ambulance, index) => {
    const vehicle = ambulances[index];
    if (ambulance.phase === 'outbound' || ambulance.phase === 'return') {
      const hospitalPoint = facilityPoints[ambulance.hospital + 1];
      const from = ambulance.phase === 'outbound' ? facilityPoints[0] : hospitalPoint;
      const to = ambulance.phase === 'outbound' ? hospitalPoint : facilityPoints[0];
      const ratio = Math.min(ambulance.route_elapsed / Math.max(ambulance.route_duration, 1), 1);
      vehicle.position.copy(from.clone().lerp(to, ratio)).add(new THREE.Vector3(0, 0.22, index === 0 ? 0.22 : -0.22));
      vehicle.visible = true;
    } else {
      vehicle.position.set(index === 0 ? 0.35 : -0.35, 0.22, 0.45);
      vehicle.visible = true;
    }
  });
  document.querySelector('#notice').textContent = data.done ? 'Episode time limit reached.' : '';
}

function animate() {
  requestAnimationFrame(animate);
  controls.update();
  const rect = mount.getBoundingClientRect();
  for (const label of labelElements) {
    const projected = label.point.clone().project(camera);
    label.element.style.left = `${(projected.x * 0.5 + 0.5) * rect.width}px`;
    label.element.style.top = `${(-projected.y * 0.5 + 0.5) * rect.height}px`;
  }
  renderer.render(scene, camera);
}
animate();

const connectionDot = document.querySelector('#connection-dot');
const connectionLabel = document.querySelector('#connection-label');
const notice = document.querySelector('#notice');
const socket = new WebSocket('ws://localhost:8000/ws/simulation');
let timer = null;
let running = false;
function send(payload) {
  if (socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify(payload));
  else notice.textContent = 'Backend connection is not ready.';
}
function stop() {
  running = false;
  if (timer) clearInterval(timer);
  timer = null;
  document.querySelector('#start').textContent = 'Resume simulation';
}
function run() {
  if (running) return;
  running = true;
  document.querySelector('#start').textContent = 'Pause simulation';
  timer = setInterval(() => send({ type: 'step' }), 850);
}

socket.addEventListener('open', () => {
  connectionDot.parentElement.classList.add('connected');
  connectionLabel.textContent = 'Backend connected';
});
socket.addEventListener('close', () => {
  connectionLabel.textContent = 'Backend disconnected';
  stop();
});
socket.addEventListener('message', event => {
  const message = JSON.parse(event.data);
  if (message.type === 'state') {
    notice.textContent = '';
    updateScene(message);
    if (message.done) stop();
  } else if (message.type === 'error') {
    notice.textContent = message.message;
    stop();
  }
});

document.querySelector('#start').addEventListener('click', () => {
  if (running) return stop();
  if (document.querySelector('#start').textContent === 'Resume simulation') return run();
  send({ type: 'start', scenario: document.querySelector('#scenario').value,
    policy: document.querySelector('#policy').value, seed: Number(document.querySelector('#seed').value) });
  run();
});
document.querySelector('#reset').addEventListener('click', () => {
  stop();
  send({ type: 'reset', scenario: document.querySelector('#scenario').value,
    policy: document.querySelector('#policy').value, seed: Number(document.querySelector('#seed').value) });
});
