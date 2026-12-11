// =====================================
// Interactive 3D Heart & Artery Blood Flow Visualizer (Three.js)
// =====================================

let scene, camera, renderer;
let heartGroup = null;
let heartMesh = null;
let arteryOuter = null;
let arteryPlaque = null;
let bloodCells = [];
let animate3D = false;

let currentRiskPct = 10;
let currentHeartRateBPM = 72;
let currentCholesterol = 190;

let isDragging = false;
let prevPointer = { x: 0, y: 0 };
let targetRotation = { x: 0.15, y: 0 };

const THEME_SCENE_BG = {
    light: 0xf1f5f9,
    dark: 0x111827
};

function getThemeSceneBg() {
    const theme = document.documentElement.getAttribute('data-theme') || 'light';
    return THEME_SCENE_BG[theme] ?? 0xf1f5f9;
}

function buildHeartGeometry() {
    const shape = new THREE.Shape();
    shape.moveTo(0, 0.35);
    shape.bezierCurveTo(0, 0.35, -0.15, 0.95, -0.75, 0.95);
    shape.bezierCurveTo(-1.45, 0.95, -1.45, 0.05, -1.45, 0.05);
    shape.bezierCurveTo(-1.45, -0.65, -0.75, -1.2, 0, -1.65);
    shape.bezierCurveTo(0.75, -1.2, 1.45, -0.65, 1.45, 0.05);
    shape.bezierCurveTo(1.45, 0.05, 1.45, 0.95, 0.75, 0.95);
    shape.bezierCurveTo(0.15, 0.95, 0, 0.35, 0, 0.35);

    const extrudeSettings = {
        depth: 0.6,
        bevelEnabled: true,
        bevelSegments: 6,
        steps: 2,
        bevelSize: 0.28,
        bevelThickness: 0.28
    };
    const geom = new THREE.ExtrudeGeometry(shape, extrudeSettings);
    geom.center();
    return geom;
}

function init3DScene() {
    const container = document.getElementById('riskContainer');
    if (!container || container.clientWidth === 0 || typeof THREE === 'undefined') return;

    if (renderer && container.contains(renderer.domElement)) {
        updateSceneThemeBackground();
        onWindowResize();
        return;
    }

    container.innerHTML = '';

    try {
        scene = new THREE.Scene();
        scene.background = new THREE.Color(getThemeSceneBg());

        const width = container.clientWidth || 320;
        const height = container.clientHeight || 260;
        camera = new THREE.PerspectiveCamera(55, width / height, 0.1, 1000);
        camera.position.set(0, 0.3, 5.8);

        renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
        renderer.setSize(width, height);
        renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
        renderer.domElement.style.cursor = 'grab';
        container.appendChild(renderer.domElement);

        heartGroup = new THREE.Group();
        scene.add(heartGroup);

        // 3D Stylized Heart
        const heartGeo = buildHeartGeometry();
        const heartMat = new THREE.MeshStandardMaterial({
            color: 0x16a34a,
            metalness: 0.35,
            roughness: 0.28,
            emissive: 0x15803d,
            emissiveIntensity: 0.22
        });
        heartMesh = new THREE.Mesh(heartGeo, heartMat);
        heartMesh.scale.set(0.85, 0.85, 0.85);
        heartMesh.position.y = 0.55;
        heartGroup.add(heartMesh);

        // Translucent Artery Vessel Below Heart
        const vesselGeo = new THREE.CylinderGeometry(0.62, 0.62, 4.6, 28, 1, true);
        const vesselMat = new THREE.MeshStandardMaterial({
            color: 0x94a3b8,
            transparent: true,
            opacity: 0.26,
            side: THREE.DoubleSide,
            roughness: 0.2
        });
        arteryOuter = new THREE.Mesh(vesselGeo, vesselMat);
        arteryOuter.rotation.z = Math.PI / 2;
        arteryOuter.position.y = -1.45;
        heartGroup.add(arteryOuter);

        // Cholesterol Plaque Ring Inside Vessel (scales with cholesterol/risk)
        const plaqueGeo = new THREE.TorusGeometry(0.5, 0.08, 12, 32);
        const plaqueMat = new THREE.MeshStandardMaterial({
            color: 0xfacc15,
            transparent: true,
            opacity: 0.72,
            roughness: 0.5
        });
        arteryPlaque = new THREE.Mesh(plaqueGeo, plaqueMat);
        arteryPlaque.rotation.y = Math.PI / 2;
        arteryPlaque.position.y = -1.45;
        heartGroup.add(arteryPlaque);

        // Flowing Red Blood Cell Particles
        bloodCells = [];
        const cellGeo = new THREE.SphereGeometry(0.085, 10, 10);
        const cellMat = new THREE.MeshStandardMaterial({
            color: 0xef4444,
            emissive: 0xb91c1c,
            emissiveIntensity: 0.35
        });
        for (let i = 0; i < 22; i++) {
            const cell = new THREE.Mesh(cellGeo, cellMat);
            cell.userData = {
                x: -2.1 + (i / 22) * 4.2,
                radius: 0.1 + Math.random() * 0.26,
                angle: Math.random() * Math.PI * 2,
                speed: 0.018 + Math.random() * 0.015
            };
            cell.position.set(
                cell.userData.x,
                -1.45 + Math.sin(cell.userData.angle) * cell.userData.radius,
                Math.cos(cell.userData.angle) * cell.userData.radius
            );
            heartGroup.add(cell);
            bloodCells.push(cell);
        }

        const keyLight = new THREE.DirectionalLight(0xffffff, 1.2);
        keyLight.position.set(4, 6, 6);
        scene.add(keyLight);

        const rimLight = new THREE.PointLight(0xf43f5e, 0.75, 22);
        rimLight.position.set(-4, -2, 4);
        scene.add(rimLight);
        scene.add(new THREE.AmbientLight(0xffffff, 0.65));

        attachOrbitListeners(renderer.domElement);
        updateRiskMeterColor(currentRiskPct, currentHeartRateBPM, currentCholesterol);

        animate3D = true;
        animateScene();
        window.addEventListener('resize', onWindowResize);
    } catch (e) {
        container.innerHTML = '<div style="font-size:2.5rem;">❤️</div>';
    }
}

function attachOrbitListeners(canvas) {
    canvas.addEventListener('pointerdown', (e) => {
        isDragging = true;
        prevPointer = { x: e.clientX, y: e.clientY };
        canvas.style.cursor = 'grabbing';
    });
    window.addEventListener('pointerup', () => {
        isDragging = false;
        canvas.style.cursor = 'grab';
    });
    window.addEventListener('pointermove', (e) => {
        if (!isDragging) return;
        const dx = e.clientX - prevPointer.x;
        const dy = e.clientY - prevPointer.y;
        targetRotation.y += dx * 0.01;
        targetRotation.x = Math.max(-0.8, Math.min(0.8, targetRotation.x + dy * 0.01));
        prevPointer = { x: e.clientX, y: e.clientY };
    });
    canvas.addEventListener('wheel', (e) => {
        e.preventDefault();
        if (!camera) return;
        camera.position.z = Math.max(3.6, Math.min(8.5, camera.position.z + e.deltaY * 0.004));
    }, { passive: false });
}

function updateSceneThemeBackground() {
    if (scene) {
        scene.background = new THREE.Color(getThemeSceneBg());
    }
}

function updateRiskMeterColor(riskPercentage, heartRateBpm = 72, cholesterol = 190) {
    currentRiskPct = Number(riskPercentage || 0);
    currentHeartRateBPM = Math.max(45, Math.min(160, Number(heartRateBpm || 72)));
    currentCholesterol = Number(cholesterol || 190);

    if (!heartMesh) return;

    let color = 0x16a34a;
    let emissive = 0x15803d;
    if (currentRiskPct > 50) {
        color = 0xef4444;
        emissive = 0xb91c1c;
    } else if (currentRiskPct > 30) {
        color = 0xf59e0b;
        emissive = 0xd97706;
    }

    heartMesh.material.color.setHex(color);
    heartMesh.material.emissive.setHex(emissive);

    if (arteryPlaque) {
        // Scale plaque thickness with cholesterol & risk
        const plaqueScale = currentCholesterol > 240 ? 1.8 : currentCholesterol > 200 ? 1.15 : 0.4;
        arteryPlaque.scale.set(1, 1, plaqueScale);
        arteryPlaque.material.opacity = currentCholesterol > 200 ? 0.78 : 0.25;
    }

    const bpmEl = document.getElementById('hudBpmBadge');
    const artEl = document.getElementById('hudArteryBadge');
    if (bpmEl) bpmEl.textContent = `${Math.round(currentHeartRateBPM)} BPM`;
    if (artEl) {
        if (currentCholesterol > 240 || currentRiskPct > 50) {
            artEl.textContent = 'Artery Flow: Narrowed';
            artEl.className = 'hud-badge hud-warn';
        } else if (currentCholesterol > 200 || currentRiskPct > 30) {
            artEl.textContent = 'Artery Flow: Moderate Plaque';
            artEl.className = 'hud-badge hud-mid';
        } else {
            artEl.textContent = 'Artery Flow: Healthy';
            artEl.className = 'hud-badge hud-ok';
        }
    }
}

function reset3DView() {
    targetRotation = { x: 0.15, y: 0 };
    if (camera) camera.position.set(0, 0.3, 5.8);
}

function demo3DState(mode) {
    if (mode === 'high') {
        updateRiskMeterColor(82, 108, 275);
    } else {
        updateRiskMeterColor(8, 66, 175);
    }
}

function animateScene() {
    if (!animate3D || !renderer || !scene || !camera) return;
    requestAnimationFrame(animateScene);
    if (document.hidden) return;

    // Realistic double-lub-dub beat synced to BPM
    const beatsPerSec = currentHeartRateBPM / 60;
    const phase = (performance.now() * 0.001 * beatsPerSec) % 1;
    const lub = Math.exp(-Math.pow((phase - 0.14) / 0.06, 2));
    const dub = 0.6 * Math.exp(-Math.pow((phase - 0.32) / 0.055, 2));
    const beatScale = 0.85 * (1 + 0.14 * (lub + dub));

    if (heartMesh) {
        heartMesh.scale.set(beatScale, beatScale, beatScale);
    }

    if (heartGroup) {
        if (!isDragging) targetRotation.y += 0.004;
        heartGroup.rotation.x += (targetRotation.x - heartGroup.rotation.x) * 0.12;
        heartGroup.rotation.y += (targetRotation.y - heartGroup.rotation.y) * 0.12;
    }

    // Flow blood cells along artery X axis
    const flowBoost = 0.7 + (currentHeartRateBPM / 80);
    const lumenRadius = currentCholesterol > 240 ? 0.2 : currentCholesterol > 200 ? 0.28 : 0.36;
    for (const cell of bloodCells) {
        cell.userData.x += cell.userData.speed * flowBoost;
        if (cell.userData.x > 2.1) cell.userData.x = -2.1;
        const r = Math.min(cell.userData.radius, lumenRadius);
        cell.position.x = cell.userData.x;
        cell.position.y = -1.45 + Math.sin(cell.userData.angle) * r;
        cell.position.z = Math.cos(cell.userData.angle) * r;
    }

    renderer.render(scene, camera);
}

function onWindowResize() {
    if (!camera || !renderer) return;
    const container = document.getElementById('riskContainer');
    if (!container || container.clientWidth === 0) return;
    camera.aspect = container.clientWidth / container.clientHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(container.clientWidth, container.clientHeight);
}
