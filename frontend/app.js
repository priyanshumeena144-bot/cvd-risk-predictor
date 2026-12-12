// =====================================
// CardioGuard AI — Clinical Suite Application Logic
// =====================================

const API_BASE = '/api';
const LOCAL_HISTORY_KEY = 'cvd_session_history';
const THEME_STORAGE_KEY = 'cvd_theme_mode';
const LANG_STORAGE_KEY = 'cvd_ui_lang';
let currentUILang = 'en';
let latestHistoryList = [];
let filteredHistoryList = [];
let deferredInstallPrompt = null;

window.addEventListener('beforeinstallprompt', (e) => {
    e.preventDefault();
    deferredInstallPrompt = e;
    const btn = document.getElementById('installAppBtn');
    if (btn) btn.style.display = 'inline-flex';
});

async function installPWA() {
    if (!deferredInstallPrompt) return;
    deferredInstallPrompt.prompt();
    await deferredInstallPrompt.userChoice;
    deferredInstallPrompt = null;
    const btn = document.getElementById('installAppBtn');
    if (btn) btn.style.display = 'none';
}

const FEATURE_KEYS = [
    'age', 'male', 'education', 'currentSmoker', 'cigsPerDay',
    'BPMeds', 'prevalentStroke', 'prevalentHyp', 'diabetes',
    'totChol', 'sysBP', 'diaBP', 'BMI', 'heartRate', 'glucose'
];

const WORKSPACE_META = {
    patient: {
        title: 'Patient Quick Check',
        subtitle: 'Guided 4-step cardiovascular screening with Explainable AI'
    },
    clinic: {
        title: 'Doctor / Clinic Console',
        subtitle: 'Rapid single-screen vitals entry, Lab Report OCR, and bilingual readout'
    },
    whatif: {
        title: 'What-If Prevention Lab',
        subtitle: 'Simulate lifestyle and treatment targets live against the CNN-LSTM model'
    },
    triage: {
        title: 'Voice & Symptom Triage',
        subtitle: 'Speak health details naturally or screen urgent symptoms'
    },
    analytics: {
        title: '3D Analytics & History',
        subtitle: 'Cardiovascular risk core visualizer, trend charts, and clinical targets'
    }
};

let currentWizardStep = 1;
let allSymptomOptions = [];
let emergencySymptomSet = new Set();
let selectedSymptoms = new Set();
let lastVoiceFeatures = null;
let lastPredictionResult = null;
let lastCapturedImageData = null;
let lastUploadedFile = null;
let simBaselinePct = null;
let simBaselineCat = null;
let simDebounceTimer = null;
let webcamStream = null;
let recognition = null;
let isRecording = false;
let historyChartInstance = null;
let vitalsChartInstance = null;

// =====================================
// Helpers: Icons, Loading, Toast
// =====================================
function refreshIcons() {
    if (window.lucide && typeof window.lucide.createIcons === 'function') {
        window.lucide.createIcons();
    }
}

function showLoading(show, text = 'Analyzing...') {
    const spinner = document.getElementById('loadingSpinner');
    const label = document.getElementById('loadingText');
    if (label) label.textContent = text;
    if (spinner) spinner.style.display = show ? 'flex' : 'none';
}

function showToast(message, type = 'info') {
    const toast = document.getElementById('toast');
    if (!toast) return;
    toast.textContent = message;
    toast.className = `toast show ${type}`;
    clearTimeout(toast._timer);
    toast._timer = setTimeout(() => toast.classList.remove('show'), 3200);
}

function escapeHtml(str) {
    return String(str ?? '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;');
}

// =====================================
// Init & Theme / Workspace Switching
// =====================================
document.addEventListener('DOMContentLoaded', () => {
    const savedTheme = localStorage.getItem(THEME_STORAGE_KEY) || 'light';
    applyThemeMode(savedTheme);

    const savedLang = localStorage.getItem(LANG_STORAGE_KEY) || 'en';
    applyLanguage(savedLang, false);

    refreshIcons();
    updateAuthUI();
    loadSymptomOptions();
    updateLiveVitalBadges();
    loadDashboard();
    syncFromWizard();

    if ('serviceWorker' in navigator) {
        navigator.serviceWorker.register('/sw.js').catch(() => {});
    }
});

function applyLanguage(lang, notify = true) {
    currentUILang = lang === 'hi' ? 'hi' : 'en';
    localStorage.setItem(LANG_STORAGE_KEY, currentUILang);
    const dict = (typeof UI_STRINGS !== 'undefined' && UI_STRINGS[currentUILang]) ? UI_STRINGS[currentUILang] : null;
    if (dict) {
        document.querySelectorAll('[data-i18n]').forEach(el => {
            const key = el.getAttribute('data-i18n');
            if (dict[key]) el.textContent = dict[key];
        });
    }
    const lbl = document.getElementById('langToggleLabel');
    if (lbl) lbl.textContent = currentUILang === 'hi' ? 'हिन्दी → EN' : 'EN / हिं';
    renderHabitTracker();
    if (notify) {
        showToast(currentUILang === 'hi' ? 'इंटरफ़ेस हिन्दी में बदला गया' : 'Switched UI to English', 'info');
    }
}

function toggleLanguage() {
    applyLanguage(currentUILang === 'en' ? 'hi' : 'en', true);
}

function applyThemeMode(mode) {
    const chosen = mode === 'dark' ? 'dark' : 'light';
    document.documentElement.setAttribute('data-theme', chosen);
    localStorage.setItem(THEME_STORAGE_KEY, chosen);

    const lbl = document.getElementById('themeToggleLabel');
    const icon = document.getElementById('themeToggleIcon');
    if (lbl) lbl.textContent = chosen === 'dark' ? 'Light Mode' : 'Dark Mode';
    if (icon) icon.setAttribute('data-lucide', chosen === 'dark' ? 'sun' : 'moon');
    refreshIcons();

    if (typeof updateSceneThemeBackground === 'function') {
        updateSceneThemeBackground();
    }
}

function toggleLightDarkMode() {
    const cur = document.documentElement.getAttribute('data-theme') || 'light';
    applyThemeMode(cur === 'dark' ? 'light' : 'dark');
}

function toggleMobileSidebar() {
    document.getElementById('appSidebar')?.classList.toggle('open');
}

function switchWorkspace(view) {
    document.querySelectorAll('.view-panel').forEach(p => p.classList.remove('active'));
    document.querySelectorAll('.nav-item').forEach(b => b.classList.remove('active'));

    document.getElementById(`view-${view}`)?.classList.add('active');
    document.querySelector(`.nav-item[data-view="${view}"]`)?.classList.add('active');
    document.getElementById('appSidebar')?.classList.remove('open');

    const meta = WORKSPACE_META[view];
    if (meta) {
        document.getElementById('topbarTitle').textContent = meta.title;
        document.getElementById('topbarSubtitle').textContent = meta.subtitle;
    }

    if (view === 'whatif') {
        resetWhatIfToCurrent();
    } else if (view === 'analytics') {
        setTimeout(() => {
            if (typeof init3DScene === 'function') init3DScene();
            loadDashboard();
            renderHabitTracker();
        }, 60);
    }
}

function syncPatientName(prefix) {
    const src = document.getElementById(`${prefix}_patientName`);
    const other = document.getElementById(`${prefix === 'w' ? 'c' : 'w'}_patientName`);
    if (src && other) other.value = src.value;
}

function getActivePatientName() {
    const cName = document.getElementById('c_patientName')?.value?.trim();
    const wName = document.getElementById('w_patientName')?.value?.trim();
    if (cName) return cName;
    if (wName) return wName;
    const user = JSON.parse(localStorage.getItem('user') || '{}');
    return [user.first_name, user.last_name].filter(Boolean).join(' ') || 'Guest Patient';
}

// =====================================
// Bidirectional Sync Across Interfaces
// =====================================
function readPayloadFromPrefix(prefix) {
    const num = (id, fallback = 0) => {
        const val = parseFloat(document.getElementById(`${prefix}_${id}`)?.value);
        return Number.isFinite(val) ? val : fallback;
    };
    return {
        male: parseInt(document.getElementById(`${prefix}_male`)?.value || '1', 10),
        age: num('age', 50),
        education: num('education', 2),
        currentSmoker: parseInt(document.getElementById(`${prefix}_currentSmoker`)?.value || '0', 10),
        cigsPerDay: num('cigsPerDay', 0),
        BPMeds: parseInt(document.getElementById(`${prefix}_BPMeds`)?.value || '0', 10),
        prevalentStroke: parseInt(document.getElementById(`${prefix}_prevalentStroke`)?.value || '0', 10),
        prevalentHyp: parseInt(document.getElementById(`${prefix}_prevalentHyp`)?.value || '0', 10),
        diabetes: parseInt(document.getElementById(`${prefix}_diabetes`)?.value || '0', 10),
        totChol: num('totChol', 200),
        sysBP: num('sysBP', 120),
        diaBP: num('diaBP', 80),
        BMI: num('BMI', 25),
        heartRate: num('heartRate', 75),
        glucose: num('glucose', 80),
    };
}

function writePayloadToPrefix(prefix, data) {
    FEATURE_KEYS.forEach(key => {
        const el = document.getElementById(`${prefix}_${key}`);
        if (el && data[key] !== undefined && data[key] !== null) {
            el.value = String(data[key]);
        }
    });
}

function applySmokingDependency(prefix) {
    const smokerSel = document.getElementById(`${prefix}_currentSmoker`);
    const cigsInput = document.getElementById(`${prefix}_cigsPerDay`);
    if (!smokerSel || !cigsInput) return;

    const cigsVal = parseFloat(cigsInput.value || '0');
    if (document.activeElement === cigsInput && cigsVal > 0) {
        smokerSel.value = '1';
    }
    if (smokerSel.value === '0') {
        cigsInput.value = '0';
        cigsInput.disabled = true;
    } else {
        cigsInput.disabled = false;
    }
}

function syncFromWizard() {
    applySmokingDependency('w');
    const data = readPayloadFromPrefix('w');
    writePayloadToPrefix('c', data);
    applySmokingDependency('c');
    updateLiveVitalBadges();
}

function syncFromClinic() {
    applySmokingDependency('c');
    const data = readPayloadFromPrefix('c');
    writePayloadToPrefix('w', data);
    applySmokingDependency('w');
    updateLiveVitalBadges();
}

function loadSampleProfile(level) {
    const sample = level === 'high'
        ? {
            male: 1, age: 64, education: 1, currentSmoker: 1, cigsPerDay: 20,
            BPMeds: 1, prevalentStroke: 0, prevalentHyp: 1, diabetes: 1,
            totChol: 268, sysBP: 166, diaBP: 98, BMI: 32.4, heartRate: 88, glucose: 165
        }
        : {
            male: 0, age: 36, education: 3, currentSmoker: 0, cigsPerDay: 0,
            BPMeds: 0, prevalentStroke: 0, prevalentHyp: 0, diabetes: 0,
            totChol: 175, sysBP: 114, diaBP: 74, BMI: 22.3, heartRate: 68, glucose: 82
        };

    writePayloadToPrefix('w', sample);
    writePayloadToPrefix('c', sample);
    updateLiveVitalBadges();
    showToast(`Loaded ${level}-risk sample profile`, 'info');
}

// =====================================
// INTERFACE 1: 4-STEP PATIENT WIZARD
// =====================================
function goWizardStep(step) {
    currentWizardStep = Math.max(1, Math.min(4, step));

    document.querySelectorAll('.wizard-step-pane').forEach(p => {
        p.classList.toggle('active', parseInt(p.dataset.pane, 10) === currentWizardStep);
    });

    document.querySelectorAll('.step-pill').forEach(pill => {
        const s = parseInt(pill.dataset.step, 10);
        pill.classList.toggle('active', s === currentWizardStep);
        pill.classList.toggle('done', s < currentWizardStep);
    });

    const prevBtn = document.getElementById('wizPrevBtn');
    const nextBtn = document.getElementById('wizNextBtn');
    const submitBtn = document.getElementById('wizSubmitBtn');

    if (prevBtn) prevBtn.disabled = currentWizardStep === 1;
    if (nextBtn) nextBtn.style.display = currentWizardStep < 4 ? 'inline-flex' : 'none';
    if (submitBtn) submitBtn.style.display = currentWizardStep === 4 ? 'inline-flex' : 'none';
}

function stepWizard(delta) {
    goWizardStep(currentWizardStep + delta);
}

function computeAndFillBMI() {
    const h = parseFloat(document.getElementById('bmiHeightCm')?.value);
    const w = parseFloat(document.getElementById('bmiWeightKg')?.value);
    if (!h || !w || h <= 0) {
        showToast('Enter both height (cm) and weight (kg).', 'warning');
        return;
    }
    const bmi = w / ((h / 100) ** 2);
    const bmiFixed = Math.max(15, Math.min(60, bmi)).toFixed(1);
    document.getElementById('w_BMI').value = bmiFixed;
    syncFromWizard();
    showToast(`Calculated BMI: ${bmiFixed} kg/m²`, 'success');
}

function updateLiveVitalBadges() {
    const d = readPayloadFromPrefix('w');
    setVitalTag('liveBadgeBP', d.sysBP >= 140 ? ['High', 'tag-high'] : d.sysBP >= 130 ? ['Elevated', 'tag-warn'] : ['Normal', 'tag-ok']);
    setVitalTag('liveBadgeChol', d.totChol >= 240 ? ['High', 'tag-high'] : d.totChol >= 200 ? ['Borderline', 'tag-warn'] : ['Desirable', 'tag-ok']);
    setVitalTag('liveBadgeBMI', d.BMI >= 30 ? ['Obese', 'tag-high'] : d.BMI >= 25 ? ['Overweight', 'tag-warn'] : ['Healthy', 'tag-ok']);
    setVitalTag('liveBadgeGluc', d.glucose >= 126 ? ['High', 'tag-high'] : d.glucose >= 100 ? ['Prediabetic', 'tag-warn'] : ['Normal', 'tag-ok']);

    const pp = Math.round(d.sysBP - d.diaBP);
    const map = ((d.sysBP + 2 * d.diaBP) / 3).toFixed(1);
    const bpInvalid = d.sysBP <= d.diaBP;

    setVitalTag('liveBadgePP', [`${pp} mmHg`, (pp > 60 || pp < 25) ? 'tag-warn' : 'tag-ok']);
    setVitalTag('liveBadgeMAP', [`${map} mmHg`, Number(map) > 100 ? 'tag-high' : Number(map) < 70 ? 'tag-warn' : 'tag-ok']);

    const cPP = document.getElementById('clinicPP');
    const cMAP = document.getElementById('clinicMAP');
    if (cPP) cPP.textContent = `${pp} mmHg`;
    if (cMAP) cMAP.textContent = `${map} mmHg`;

    const wWarn = document.getElementById('bpWarningBanner');
    const cWarn = document.getElementById('clinicBpWarningBanner');
    if (wWarn) wWarn.style.display = bpInvalid ? 'block' : 'none';
    if (cWarn) cWarn.style.display = bpInvalid ? 'block' : 'none';
}

function setVitalTag(id, [text, cls]) {
    const el = document.getElementById(id);
    if (!el) return;
    el.textContent = text;
    el.className = `status-tag ${cls}`;
}

async function submitWizardPrediction(event) {
    event.preventDefault();
    const payload = readPayloadFromPrefix('w');
    if (payload.sysBP <= payload.diaBP) {
        showToast('Systolic BP must be greater than Diastolic BP.', 'error');
        return;
    }
    await runPredictionRequest(payload, 'patientResultContainer');
}

async function submitClinicPrediction(event) {
    event.preventDefault();
    const payload = readPayloadFromPrefix('c');
    if (payload.sysBP <= payload.diaBP) {
        showToast('Systolic BP must be greater than Diastolic BP.', 'error');
        return;
    }
    await runPredictionRequest(payload, 'clinicResultContainer');
}

async function runPredictionRequest(payload, targetContainerId) {
    showLoading(true, 'Running CNN-LSTM & Explainable AI...');
    try {
        const headers = { 'Content-Type': 'application/json' };
        const token = localStorage.getItem('token');
        if (token) headers['Authorization'] = `Bearer ${token}`;

        const res = await fetch(`${API_BASE}/predictions/predict`, {
            method: 'POST',
            headers,
            body: JSON.stringify(payload)
        });
        const data = await res.json();
        if (!res.ok) {
            showToast(data.message || 'Prediction failed', 'error');
            showLoading(false);
            return;
        }

        saveAndDisplayPrediction(data.prediction || data, targetContainerId);
        showToast('Risk prediction complete!', 'success');
    } catch (err) {
        showToast('Error connecting to prediction server.', 'error');
    }
    showLoading(false);
}

function saveAndDisplayPrediction(prediction, containerId) {
    const patientName = getActivePatientName();
    prediction.patient_name = patientName;
    lastPredictionResult = prediction;
    renderPredictionBento(prediction, containerId);

    const history = JSON.parse(localStorage.getItem(LOCAL_HISTORY_KEY) || '[]');
    history.unshift({
        patient_name: patientName,
        risk_percentage: prediction.risk_percentage,
        risk_category: prediction.risk_category,
        heart_age: prediction.heart_age,
        derived_vitals: prediction.derived_vitals,
        normalized_features: prediction.normalized_features,
        created_at: prediction.created_at || new Date().toISOString()
    });
    localStorage.setItem(LOCAL_HISTORY_KEY, JSON.stringify(history.slice(0, 30)));
    loadDashboard();
}

function renderDriversHtml(drivers) {
    if (!drivers || !drivers.length) {
        return `<p class="field-hint">Driver attribution unavailable.</p>`;
    }
    const maxAbs = Math.max(...drivers.map(d => Math.abs(d.impact_pct)), 5);
    return drivers.slice(0, 6).map(d => {
        const width = Math.min(100, Math.round((Math.abs(d.impact_pct) / maxAbs) * 100));
        const sign = d.impact_pct > 0 ? `+${d.impact_pct.toFixed(1)}%` : `${d.impact_pct.toFixed(1)}%`;
        const fillCls = d.direction === 'increases' ? 'fill-up' : (d.direction === 'protective' ? 'fill-down' : 'fill-neutral');
        return `
            <div class="driver-row">
                <div class="driver-meta">
                    <strong>${escapeHtml(d.label)} <span class="field-hint">(${escapeHtml(d.current_display)})</span></strong>
                    <span class="mono">${sign}</span>
                </div>
                <div class="driver-bar-track">
                    <div class="driver-bar-fill ${fillCls}" style="width:${width}%;"></div>
                </div>
            </div>
        `;
    }).join('');
}

function renderPredictionBento(pred, containerId) {
    const container = document.getElementById(containerId);
    if (!container) return;

    const pctNum = Math.max(0, Math.min(100, Number(pred.risk_percentage ?? (pred.risk_score * 100) ?? 0)));
    const cat = (pred.risk_category || 'low').toLowerCase();
    const metaMap = {
        high: { cls: 'risk-high', label: 'High 10-Year CVD Risk' },
        medium: { cls: 'risk-medium', label: 'Moderate 10-Year CVD Risk' },
        low: { cls: 'risk-low', label: 'Low 10-Year CVD Risk' }
    };
    const meta = metaMap[cat] || metaMap.low;

    const arcTotal = 213.6;
    const arcOffset = arcTotal - (arcTotal * (pctNum / 100));

    const recs = pred.detailed_recommendations || (pred.recommendations || []).map(text => {
        const parts = String(text).split(':');
        return { title: parts[0], description: parts.slice(1).join(':').trim() };
    });

    const ha = pred.heart_age;
    const dv = pred.derived_vitals;
    const labs = pred.suggested_labs || [];
    const dict = (typeof UI_STRINGS !== 'undefined' && UI_STRINGS[currentUILang]) || UI_STRINGS.en;

    const heartAgeDesc = ha
        ? (currentUILang === 'hi'
            ? `आपकी वास्तविक उम्र ${ha.actual_age} है, लेकिन आपके बीपी, कोलेस्ट्रॉल और धूम्रपान प्रोफाइल के आधार पर आपका हृदय जोखिम ${ha.heart_age}-वर्षीय व्यक्ति जैसा है।`
            : `Your actual age is ${ha.actual_age}, but based on your BP, cholesterol & smoking profile, your cardiovascular risk matches a ${ha.heart_age}-year-old.`)
        : '';

    const heartAgeHtml = ha ? `
        <div class="grid-2" style="margin-top:0.85rem;">
            <div class="target-tile">
                <span>${currentUILang === 'hi' ? 'अनुमानित हार्ट एज (Heart Age)' : 'Estimated Heart Age'}</span>
                <strong class="${ha.delta_years > 3 ? 'text-danger' : ''}">${ha.heart_age} yrs</strong>
                <small class="field-hint">${escapeHtml(heartAgeDesc)}</small>
            </div>
            <div class="target-tile">
                <span>Pulse Pressure / MAP</span>
                <strong>${dv ? dv.pulse_pressure : '--'} / ${dv ? dv.map : '--'}</strong>
                <small class="field-hint">${dv ? escapeHtml(dv.pulse_pressure_status) : ''}</small>
            </div>
        </div>
    ` : '';

    const labsHtml = labs.length ? `
        <div style="margin-top:1rem;">
            <h4 style="font-size:0.92rem;margin-bottom:0.45rem;">${escapeHtml(dict.res_labs_title)}</h4>
            <ul style="padding-left:1.15rem;font-size:0.85rem;color:var(--text-secondary);">
                ${labs.map(l => `<li style="margin-bottom:0.25rem;">${escapeHtml(l)}</li>`).join('')}
            </ul>
        </div>
    ` : '';

    const doctorQuestions = currentUILang === 'hi'
        ? [
            'क्या इन परिणामों के आधार पर मुझे फास्टिंग लिपिड प्रोफाइल और HbA1c जांच करानी चाहिए?',
            'मेरे लिए सुरक्षित ब्लड प्रेशर और कोलेस्ट्रॉल लक्ष्य क्या होना चाहिए?',
            'क्या अगले 3 महीनों में जीवनशैली बदलाव काफी हैं या दवा की जरूरत है?'
        ]
        : [
            'Should I confirm a fasting lipid panel and HbA1c based on these numbers?',
            'What target blood pressure and cholesterol range is safest for my profile?',
            'Are lifestyle changes sufficient for 3 months or is preventive medication advised?'
        ];

    const questionsHtml = `
        <div style="margin-top:1rem;">
            <h4 style="font-size:0.92rem;margin-bottom:0.45rem;">${escapeHtml(dict.res_questions_title)}</h4>
            <ul style="padding-left:1.15rem;font-size:0.85rem;color:var(--text-secondary);">
                ${doctorQuestions.map(q => `<li style="margin-bottom:0.25rem;">${escapeHtml(q)}</li>`).join('')}
            </ul>
        </div>
    `;

    container.innerHTML = `
        <div class="result-bento-grid">
            <div class="bento-card">
                <div class="risk-score-banner ${meta.cls}">
                    <div class="gauge-box">
                        <svg viewBox="0 0 176 110" aria-hidden="true">
                            <path d="M 20 94 A 68 68 0 0 1 156 94" fill="none" stroke="rgba(255,255,255,0.28)" stroke-width="13" stroke-linecap="round"/>
                            <path d="M 20 94 A 68 68 0 0 1 156 94" fill="none" stroke="#ffffff" stroke-width="13" stroke-linecap="round"
                                  stroke-dasharray="${arcTotal}" stroke-dashoffset="${arcOffset.toFixed(2)}"/>
                        </svg>
                        <div class="gauge-number" data-count-target="${pctNum.toFixed(2)}">0.00%</div>
                    </div>
                    <div>
                        <h3 style="font-size:1.35rem;margin-bottom:0.25rem;">${meta.label}</h3>
                        <p style="font-size:0.88rem;opacity:0.92;">CNN-LSTM 10-Year Coronary Heart Disease Probability</p>
                    </div>
                </div>

                ${heartAgeHtml}

                <div style="display:flex;gap:0.55rem;flex-wrap:wrap;margin:1rem 0;">
                    <button type="button" class="btn-secondary" onclick="switchWorkspace('whatif')">
                        <i data-lucide="sliders-horizontal"></i> Test in What-If Lab
                    </button>
                    <button type="button" class="btn-ghost" onclick="openAssistantDrawer()">
                        <i data-lucide="sparkles"></i> Ask AI About Result
                    </button>
                    <button type="button" class="btn-ghost" onclick="downloadInstantPdf()">
                        <i data-lucide="file-down"></i> ${escapeHtml(dict.res_pdf_btn)}
                    </button>
                    <button type="button" class="btn-ghost" onclick="copyDoctorSummary()">
                        <i data-lucide="share-2"></i> ${escapeHtml(dict.res_copy_btn)}
                    </button>
                </div>

                <h4 style="font-size:0.95rem;margin-bottom:0.55rem;">${escapeHtml(dict.res_action_plan)}</h4>
                ${recs.map((r, i) => `
                    <div class="rec-item">
                        <strong>${i + 1}. ${escapeHtml(r.title)}</strong>
                        <p>${escapeHtml(r.description)}</p>
                    </div>
                `).join('')}
            </div>

            <div class="bento-card">
                <div class="card-title-bar" style="margin-bottom:0.75rem;">
                    <div>
                        <h3><i data-lucide="bar-chart-3"></i> ${escapeHtml(dict.res_drivers_title)}</h3>
                        <p class="card-subtitle">${escapeHtml(dict.res_drivers_sub)}</p>
                    </div>
                </div>
                <div class="drivers-list">
                    ${renderDriversHtml(pred.risk_drivers || [])}
                </div>
                ${labsHtml}
                ${questionsHtml}
            </div>
        </div>
    `;
    container.style.display = 'block';
    refreshIcons();

    const numEl = container.querySelector('.gauge-number');
    animateCountUp(numEl, pctNum);
    container.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

function animateCountUp(el, target) {
    if (!el) return;
    const duration = 550;
    const start = performance.now();
    function frame(now) {
        const progress = Math.min(1, (now - start) / duration);
        el.textContent = `${(target * progress).toFixed(2)}%`;
        if (progress < 1) requestAnimationFrame(frame);
    }
    requestAnimationFrame(frame);
}

// =====================================
// INTERFACE 2: LAB REPORT OCR & CAMERA
// =====================================
async function startWebcam() {
    const video = document.getElementById('cameraVideo');
    const img = document.getElementById('capturedPhotoImg');
    const placeholder = document.getElementById('cameraPlaceholder');
    const captureBtn = document.getElementById('capturePhotoBtn');
    const stopBtn = document.getElementById('stopCameraBtn');

    if (!navigator.mediaDevices?.getUserMedia) {
        showToast('Camera unavailable in this browser. Use Upload Report instead.', 'warning');
        return;
    }

    try {
        webcamStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' } });
        video.srcObject = webcamStream;
        video.style.display = 'block';
        img.style.display = 'none';
        placeholder.style.display = 'none';
        captureBtn.disabled = false;
        stopBtn.style.display = 'inline-flex';
    } catch (err) {
        showToast('Camera permission denied. Use Upload Report instead.', 'warning');
    }
}

function capturePhoto() {
    const video = document.getElementById('cameraVideo');
    const canvas = document.getElementById('cameraCanvas');
    const img = document.getElementById('capturedPhotoImg');
    if (!video || !canvas || !video.videoWidth) return;

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext('2d').drawImage(video, 0, 0);
    lastCapturedImageData = canvas.toDataURL('image/png');
    lastUploadedFile = null;

    img.src = lastCapturedImageData;
    img.style.display = 'block';
    video.style.display = 'none';
    stopWebcam();
    document.getElementById('runOcrBtn').style.display = 'inline-flex';
    showToast('Photo captured! Click Extract Vitals from Image.', 'success');
}

function stopWebcam() {
    if (webcamStream) {
        webcamStream.getTracks().forEach(t => t.stop());
        webcamStream = null;
    }
    const video = document.getElementById('cameraVideo');
    const captureBtn = document.getElementById('capturePhotoBtn');
    const stopBtn = document.getElementById('stopCameraBtn');
    if (video) video.style.display = 'none';
    if (captureBtn) captureBtn.disabled = true;
    if (stopBtn) stopBtn.style.display = 'none';
}

function handleCameraFileUpload(event) {
    const file = event.target.files?.[0];
    if (!file) return;
    stopWebcam();
    lastUploadedFile = file;
    lastCapturedImageData = null;

    const reader = new FileReader();
    reader.onload = (e) => {
        const img = document.getElementById('capturedPhotoImg');
        const placeholder = document.getElementById('cameraPlaceholder');
        img.src = e.target.result;
        img.style.display = 'block';
        if (placeholder) placeholder.style.display = 'none';
        document.getElementById('runOcrBtn').style.display = 'inline-flex';
        showToast('Report image loaded!', 'success');
    };
    reader.readAsDataURL(file);
}

async function extractLabReportVitals() {
    const statusBox = document.getElementById('ocrStatusBox');
    showLoading(true, 'Scanning lab report image...');

    try {
        let res;
        if (lastUploadedFile) {
            const fd = new FormData();
            fd.append('image', lastUploadedFile);
            res = await fetch(`${API_BASE}/predictions/extract-image`, { method: 'POST', body: fd });
        } else if (lastCapturedImageData) {
            res = await fetch(`${API_BASE}/predictions/extract-image`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ image_data: lastCapturedImageData })
            });
        } else {
            showToast('Capture or upload a lab report image first.', 'warning');
            showLoading(false);
            return;
        }

        const data = await res.json();
        if (data.extracted && Object.keys(data.extracted).length > 0) {
            const merged = { ...readPayloadFromPrefix('c'), ...data.extracted };
            writePayloadToPrefix('c', merged);
            writePayloadToPrefix('w', merged);
            updateLiveVitalBadges();
            showToast('Extracted vitals applied to Clinical Intake!', 'success');
        }
        if (statusBox) {
            statusBox.style.display = 'block';
            statusBox.textContent = data.summary || 'Image processed.';
        }
    } catch (err) {
        showToast('Failed scanning report image.', 'error');
    }
    showLoading(false);
}

// =====================================
// INTERFACE 3: WHAT-IF PREVENTION LAB
// =====================================
function resetWhatIfToCurrent() {
    const base = lastPredictionResult?.normalized_features || readPayloadFromPrefix('w');
    const sliderKeys = ['sysBP', 'totChol', 'BMI', 'cigsPerDay', 'glucose', 'heartRate'];

    sliderKeys.forEach(k => {
        const sl = document.getElementById(`sim_${k}`);
        if (sl && base[k] !== undefined) sl.value = base[k];
    });
    updateSliderLabels();
    runWhatIfSimulation(true);
}

function updateSliderLabels() {
    document.getElementById('simVal_sysBP').textContent = `${document.getElementById('sim_sysBP').value} mmHg`;
    document.getElementById('simVal_totChol').textContent = `${document.getElementById('sim_totChol').value} mg/dL`;
    document.getElementById('simVal_BMI').textContent = `${parseFloat(document.getElementById('sim_BMI').value).toFixed(1)}`;
    document.getElementById('simVal_cigsPerDay').textContent = `${document.getElementById('sim_cigsPerDay').value} / day`;
    document.getElementById('simVal_glucose').textContent = `${document.getElementById('sim_glucose').value} mg/dL`;
    document.getElementById('simVal_heartRate').textContent = `${document.getElementById('sim_heartRate').value} bpm`;
}

function onWhatIfSliderInput() {
    updateSliderLabels();
    clearTimeout(simDebounceTimer);
    simDebounceTimer = setTimeout(() => runWhatIfSimulation(false), 160);
}

function applyIdealPreset() {
    document.getElementById('sim_sysBP').value = 118;
    document.getElementById('sim_totChol').value = 180;
    document.getElementById('sim_BMI').value = 22.5;
    document.getElementById('sim_cigsPerDay').value = 0;
    document.getElementById('sim_glucose').value = 85;
    document.getElementById('sim_heartRate').value = 70;
    updateSliderLabels();
    runWhatIfSimulation(false);
}

async function runWhatIfSimulation(isBaseline) {
    const base = { ...(lastPredictionResult?.normalized_features || readPayloadFromPrefix('w')) };
    const cigs = parseFloat(document.getElementById('sim_cigsPerDay').value);
    const payload = {
        ...base,
        sysBP: parseFloat(document.getElementById('sim_sysBP').value),
        totChol: parseFloat(document.getElementById('sim_totChol').value),
        BMI: parseFloat(document.getElementById('sim_BMI').value),
        cigsPerDay: cigs,
        currentSmoker: cigs > 0 ? 1 : 0,
        glucose: parseFloat(document.getElementById('sim_glucose').value),
        heartRate: parseFloat(document.getElementById('sim_heartRate').value),
    };

    try {
        const res = await fetch(`${API_BASE}/predictions/simulate`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });
        if (!res.ok) return;
        const data = await res.json();

        const pct = Number(data.risk_percentage || 0);
        const cat = String(data.risk_category || 'low').toUpperCase();

        if (isBaseline || simBaselinePct === null) {
            simBaselinePct = pct;
            simBaselineCat = cat;
            document.getElementById('simBaselinePct').textContent = `${simBaselinePct.toFixed(2)}%`;
            document.getElementById('simBaselineCat').textContent = `${simBaselineCat} RISK`;
        }

        document.getElementById('simNewPct').textContent = `${pct.toFixed(2)}%`;
        const newCatEl = document.getElementById('simNewCat');
        newCatEl.textContent = `${cat} RISK`;
        newCatEl.className = `status-tag ${cat === 'HIGH' ? 'tag-high' : cat === 'MEDIUM' ? 'tag-warn' : 'tag-ok'}`;

        const diff = pct - simBaselinePct;
        const banner = document.getElementById('simDeltaBanner');
        if (Math.abs(diff) < 0.05) {
            banner.className = 'delta-banner tag-warn';
            banner.textContent = 'Baseline matched — drag any slider left to simulate improvements';
        } else if (diff < 0) {
            banner.className = 'delta-banner tag-ok';
            banner.textContent = `Projected Risk Reduction: ${diff.toFixed(2)} percentage points`;
        } else {
            banner.className = 'delta-banner tag-high';
            banner.textContent = `Projected Risk Increase: +${diff.toFixed(2)} percentage points`;
        }

        document.getElementById('simDriversList').innerHTML = renderDriversHtml(data.risk_drivers || []);
    } catch (err) {
        console.error('Simulation error:', err);
    }
}

// =====================================
// INTERFACE 4: VOICE AI & SYMPTOM TRIAGE
// =====================================
async function loadSymptomOptions() {
    try {
        const res = await fetch(`${API_BASE}/symptoms/options`);
        if (!res.ok) return;
        const data = await res.json();
        allSymptomOptions = data.symptoms || [];
        emergencySymptomSet = new Set(data.emergency_symptoms || []);
        renderSymptomChips();
    } catch (err) {
        console.error('Failed to load symptom options:', err);
    }
}

function renderSymptomChips(filterText = '') {
    const container = document.getElementById('symptomChipsContainer');
    if (!container) return;
    const query = filterText.trim().toLowerCase();
    const filtered = allSymptomOptions.filter(s => s.includes(query));

    container.innerHTML = filtered.map(symptom => {
        const classes = [
            'symptom-chip',
            selectedSymptoms.has(symptom) ? 'selected' : '',
            emergencySymptomSet.has(symptom) ? 'emergency-flag' : ''
        ].filter(Boolean).join(' ');
        return `<button type="button" class="${classes}" onclick="toggleSymptom('${escapeHtml(symptom)}')">${escapeHtml(symptom)}</button>`;
    }).join('');

    const countEl = document.getElementById('selectedSymptomCount');
    if (countEl) countEl.textContent = selectedSymptoms.size;
}

function filterSymptomChips() {
    renderSymptomChips(document.getElementById('symptomFilter')?.value || '');
}

function toggleSymptom(symptom) {
    if (selectedSymptoms.has(symptom)) selectedSymptoms.delete(symptom);
    else selectedSymptoms.add(symptom);
    filterSymptomChips();
}

function fillSymptomExample(type) {
    selectedSymptoms.clear();
    const notes = document.getElementById('symptomFreeText');
    if (type === 'viral') {
        ['fever', 'cough', 'body pain', 'headache'].forEach(s => selectedSymptoms.add(s));
        if (notes) notes.value = 'I have fever, cough, body pain and headache since yesterday.';
    } else {
        ['chest pain', 'shortness of breath', 'sweating'].forEach(s => selectedSymptoms.add(s));
        if (notes) notes.value = 'Sudden chest pain with shortness of breath and sweating.';
    }
    filterSymptomChips();
}

function clearSymptoms() {
    selectedSymptoms.clear();
    document.getElementById('symptomFreeText').value = '';
    document.getElementById('symptomFilter').value = '';
    renderSymptomChips();
    document.getElementById('symptomResultContainer').style.display = 'none';
}

async function checkSymptoms() {
    const freeText = document.getElementById('symptomFreeText')?.value || '';
    const selected = Array.from(selectedSymptoms);
    if (!selected.length && !freeText.trim()) {
        showToast('Select or describe at least one symptom.', 'warning');
        return;
    }

    showLoading(true, 'Evaluating symptom triage...');
    try {
        const res = await fetch(`${API_BASE}/symptoms/check`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ selected_symptoms: selected, free_text: freeText })
        });
        const data = await res.json();
        const box = document.getElementById('symptomResultContainer');
        let html = '';
        if (data.emergency) {
            const dict = (typeof UI_STRINGS !== 'undefined' && UI_STRINGS[currentUILang]) || UI_STRINGS.en;
            html += `
                <div class="emergency-alert">
                    <div style="margin-bottom:0.5rem;">${escapeHtml(dict.emergency_checklist_title)}</div>
                    <ul style="padding-left:1.2rem;font-weight:500;font-size:0.86rem;line-height:1.5;">
                        ${dict.emergency_steps.map(st => `<li>${escapeHtml(st)}</li>`).join('')}
                    </ul>
                    <button type="button" class="btn-ghost" style="margin-top:0.65rem;" onclick="copyEmergencySummary()">
                        Copy Urgent Symptom Summary
                    </button>
                </div>
            `;
        }
        if (data.matches?.length) {
            html += data.matches.map((m, i) => `
                <div class="rec-item">
                    <strong>${i + 1}. ${escapeHtml(m.disease)} (${m.confidence}% match)</strong>
                    <p><strong>Matched:</strong> ${m.matched.map(escapeHtml).join(', ')}</p>
                    <p><strong>Doctor Advice:</strong> ${escapeHtml(m.doctor)}</p>
                    <p><strong>Care:</strong> ${escapeHtml(m.care)}</p>
                </div>
            `).join('');
        } else {
            html += `<div class="rec-item"><strong>No strong rule match</strong><p>Please consult a qualified doctor for an accurate clinical evaluation.</p></div>`;
        }
        box.innerHTML = html;
        box.style.display = 'block';
    } catch (err) {
        showToast('Symptom check failed.', 'error');
    }
    showLoading(false);
}

function fillVoiceSample() {
    document.getElementById('voiceTranscript').value =
        'Male, age 52, BMI 29.4, BP 145 over 92, smoker 10 cigarettes per day, cholesterol 235, glucose 112, heart rate 82, hypertension.';
}

function toggleVoiceRecording() {
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
        showToast('Browser Speech API unavailable — type or paste text below.', 'warning');
        return;
    }

    const btn = document.getElementById('micRecordBtn');
    const status = document.getElementById('micStatusText');
    const box = document.getElementById('voiceTranscript');
    const wave = document.getElementById('voiceWaveform');

    if (isRecording && recognition) {
        recognition.stop();
        return;
    }

    recognition = new SpeechRecognition();
    recognition.lang = document.getElementById('voiceLangSelect')?.value || 'en-US';
    recognition.continuous = false;
    recognition.interimResults = true;

    recognition.onstart = () => {
        isRecording = true;
        btn.textContent = 'Stop Recording';
        wave?.classList.add('active');
        status.textContent = 'Listening... speak clearly.';
    };

    recognition.onresult = (e) => {
        let text = '';
        for (let i = 0; i < e.results.length; i++) text += e.results[i][0].transcript + ' ';
        box.value = text.trim();
    };

    recognition.onend = () => {
        isRecording = false;
        btn.textContent = 'Start Recording';
        wave?.classList.remove('active');
        status.textContent = box.value ? 'Captured! Click Extract 15 Features & Predict.' : 'Ready to listen';
    };

    recognition.start();
}

async function runVoiceExtractionAndPredict() {
    const text = document.getElementById('voiceTranscript')?.value?.trim() || '';
    if (!text) {
        showToast('Please speak or enter health details first.', 'warning');
        return;
    }

    showLoading(true, 'Extracting 15 features & predicting...');
    try {
        const res = await fetch(`${API_BASE}/predictions/extract-voice`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text, predict: true })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.message || 'Extraction failed');

        lastVoiceFeatures = data.named_features;
        const labels = ['Sex', 'Age', 'Edu', 'Smoker', 'Cigs', 'BPMeds', 'Stroke', 'Hyp', 'Diab', 'Chol', 'SysBP', 'DiaBP', 'BMI', 'HR', 'Gluc'];
        document.getElementById('extractionSourceBadge').textContent = data.source === 'gemini' ? 'Gemini AI' : 'Smart Parser';
        document.getElementById('voiceFeaturesGrid').innerHTML = labels.map((lbl, i) => `
            <div class="feature-cell"><span>${lbl}</span><strong>${data.features[i]}</strong></div>
        `).join('');
        document.getElementById('voiceExtractedBox').style.display = 'block';

        if (data.prediction) {
            saveAndDisplayPrediction(data.prediction, 'voiceResultContainer');
            showToast('Voice assessment complete!', 'success');
        }
    } catch (err) {
        showToast(err.message || 'Voice extraction failed.', 'error');
    }
    showLoading(false);
}

function applyVoiceFeaturesToForm() {
    if (!lastVoiceFeatures) return;
    writePayloadToPrefix('w', lastVoiceFeatures);
    writePayloadToPrefix('c', lastVoiceFeatures);
    updateLiveVitalBadges();
    switchWorkspace('whatif');
    showToast('Loaded extracted values into What-If Lab & Wizard!', 'success');
}

function speakLatestAssessment() {
    if (!('speechSynthesis' in window)) {
        showToast('Speech synthesis unsupported here.', 'warning');
        return;
    }
    const history = JSON.parse(localStorage.getItem(LOCAL_HISTORY_KEY) || '[]');
    const latest = lastPredictionResult || history[0];
    if (!latest) {
        showToast('Run a prediction first to speak the result.', 'warning');
        return;
    }

    const lang = document.getElementById('kioskSpeakLang')?.value || 'en';
    const pct = Number(latest.risk_percentage || 0).toFixed(1);
    const cat = String(latest.risk_category || 'low').toLowerCase();
    const text = lang === 'hi'
        ? `आपका 10 साल का हृदय रोग जोखिम ${pct} प्रतिशत है। यह ${cat === 'high' ? 'अधिक' : cat === 'medium' ? 'मध्यम' : 'कम'} जोखिम श्रेणी में है।`
        : `Your 10-year cardiovascular risk estimate is ${pct} percent, categorized as ${cat} risk. Please review your personalized recommendations with a physician.`;

    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    utter.lang = lang === 'hi' ? 'hi-IN' : 'en-US';
    window.speechSynthesis.speak(utter);
    showToast('Speaking assessment readout...', 'info');
}

// =====================================
// AI HEART ASSISTANT DRAWER
// =====================================
function openAssistantDrawer() {
    document.getElementById('assistantBackdrop')?.classList.add('open');
}

function closeAssistantDrawer() {
    document.getElementById('assistantBackdrop')?.classList.remove('open');
}

function sendSuggestedQuestion(q) {
    document.getElementById('assistantInput').value = q;
    submitAssistantQuestion(q);
}

function handleAssistantSubmit(event) {
    event.preventDefault();
    const input = document.getElementById('assistantInput');
    const q = input.value.trim();
    if (!q) return;
    input.value = '';
    submitAssistantQuestion(q);
}

async function submitAssistantQuestion(question) {
    const msgBox = document.getElementById('assistantMessages');
    msgBox.innerHTML += `<div class="chat-bubble chat-user">${escapeHtml(question)}</div>`;
    msgBox.scrollTop = msgBox.scrollHeight;

    const context = lastPredictionResult || {
        risk_percentage: null,
        risk_category: 'unknown',
        normalized_features: readPayloadFromPrefix('w')
    };

    try {
        const res = await fetch(`${API_BASE}/predictions/ask-assistant`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ question, context })
        });
        const data = await res.json();
        msgBox.innerHTML += `<div class="chat-bubble chat-ai">${escapeHtml(data.answer)}</div>`;
    } catch (err) {
        msgBox.innerHTML += `<div class="chat-bubble chat-ai">Unable to reach assistant right now.</div>`;
    }
    msgBox.scrollTop = msgBox.scrollHeight;
}

// =====================================
// PDF / CSV EXPORTS & 3D ANALYTICS
// =====================================
async function downloadInstantPdf() {
    if (!lastPredictionResult) return;
    const patientName = lastPredictionResult.patient_name || getActivePatientName();

    showLoading(true, 'Generating PDF report...');
    try {
        const res = await fetch(`${API_BASE}/export/pdf/instant`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                patient_name: patientName,
                risk_category: lastPredictionResult.risk_category,
                risk_percentage: lastPredictionResult.risk_percentage,
                normalized_features: lastPredictionResult.normalized_features,
                recommendations: lastPredictionResult.recommendations || [],
                heart_age: lastPredictionResult.heart_age,
                derived_vitals: lastPredictionResult.derived_vitals,
                risk_drivers: lastPredictionResult.risk_drivers,
                suggested_labs: lastPredictionResult.suggested_labs
            })
        });
        if (!res.ok) throw new Error('PDF generation failed');
        const blob = await res.blob();
        const url = window.URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = 'CardioGuard_Assessment_Report.pdf';
        a.click();
        window.URL.revokeObjectURL(url);
        showToast('PDF downloaded!', 'success');
    } catch (err) {
        showToast('Could not generate PDF.', 'error');
    }
    showLoading(false);
}

async function loadDashboard() {
    const localHistory = JSON.parse(localStorage.getItem(LOCAL_HISTORY_KEY) || '[]');
    let latest = localHistory[0] || null;
    let trendItems = localHistory.slice().reverse();

    const token = localStorage.getItem('token');
    if (token) {
        try {
            const res = await fetch(`${API_BASE}/predictions/history?limit=10`, {
                headers: { 'Authorization': `Bearer ${token}` }
            });
            if (res.ok) {
                const data = await res.json();
                if (data.predictions?.length) {
                    trendItems = data.predictions.slice().reverse().map(p => ({
                        id: p.id,
                        risk_percentage: p.risk_percentage,
                        risk_category: p.risk_category,
                        created_at: p.created_at,
                        normalized_features: {
                            sysBP: p.health_metrics?.systolic_bp,
                            diaBP: p.health_metrics?.diastolic_bp,
                            totChol: p.health_metrics?.cholesterol,
                            BMI: p.health_metrics?.bmi,
                            heartRate: p.health_metrics?.heart_rate
                        }
                    }));
                    latest = trendItems[trendItems.length - 1];
                }
            }
        } catch (err) {
            console.error('History fetch error:', err);
        }
    }

    const pctEl = document.getElementById('dashRiskPercent');
    const lblEl = document.getElementById('dashRiskLabel');

    if (latest) {
        const pct = Number(latest.risk_percentage || 0);
        const f = latest.normalized_features || {};
        if (pctEl) pctEl.textContent = `${pct.toFixed(2)}%`;
        if (lblEl) lblEl.textContent = `${String(latest.risk_category || 'low').toUpperCase()} Risk · ${Math.round(f.heartRate || 72)} BPM`;
        if (typeof updateRiskMeterColor === 'function') updateRiskMeterColor(pct, f.heartRate || 72, f.totChol || 190);

        document.getElementById('dashBP').textContent = (f.sysBP && f.diaBP) ? `${Math.round(f.sysBP)}/${Math.round(f.diaBP)}` : '--';
        document.getElementById('dashChol').textContent = f.totChol ? `${Math.round(f.totChol)} mg/dL` : '--';
        document.getElementById('dashBMI').textContent = f.BMI ? Number(f.BMI).toFixed(1) : '--';
        document.getElementById('dashHR').textContent = f.heartRate ? `${Math.round(f.heartRate)} bpm` : '--';
    } else {
        if (pctEl) pctEl.textContent = '--%';
        if (lblEl) lblEl.textContent = 'Run a prediction to view live telemetry';
    }

    latestHistoryList = trendItems.slice().reverse();
    populatePatientFilter(latestHistoryList);
    applyPatientFilterAndRender();
    renderHabitTracker();
}

function populatePatientFilter(items) {
    const sel = document.getElementById('historyPatientFilter');
    if (!sel) return;
    const prev = sel.value || 'all';
    const names = Array.from(new Set(items.map(i => i.patient_name || 'Guest Patient')));
    sel.innerHTML = `<option value="all">All Patients (${items.length})</option>` +
        names.map(n => `<option value="${escapeHtml(n)}">${escapeHtml(n)}</option>`).join('');
    sel.value = names.includes(prev) ? prev : 'all';
}

function onPatientFilterChange() {
    applyPatientFilterAndRender();
}

function applyPatientFilterAndRender() {
    const sel = document.getElementById('historyPatientFilter');
    const chosen = sel?.value || 'all';
    const filteredDesc = chosen === 'all'
        ? latestHistoryList
        : latestHistoryList.filter(i => (i.patient_name || 'Guest Patient') === chosen);

    filteredHistoryList = filteredDesc;
    const trendAsc = filteredDesc.slice().reverse();
    const latest = filteredDesc[0] || null;
    renderHistoryChart(trendAsc);
    renderVitalsCompareChart(latest);
    renderHistoryTable(filteredDesc);
    populateVisitComparison(filteredDesc);
}

function populateVisitComparison(items) {
    const selA = document.getElementById('compareVisitA');
    const selB = document.getElementById('compareVisitB');
    const resBox = document.getElementById('visitComparisonResult');
    if (!selA || !selB || !resBox) return;

    if (items.length < 2) {
        selA.innerHTML = '<option>Need 2+ records</option>';
        selB.innerHTML = '<option>Need 2+ records</option>';
        resBox.innerHTML = '<div class="target-tile"><span>Record 2+ predictions</span><strong>Compare Visits</strong></div>';
        return;
    }

    const opts = items.map((item, idx) => {
        const dt = item.created_at ? new Date(item.created_at).toLocaleString() : `Visit ${idx + 1}`;
        return `<option value="${idx}">#${idx + 1} — ${escapeHtml(dt)} (${Number(item.risk_percentage || 0).toFixed(1)}%)</option>`;
    }).join('');
    selA.innerHTML = opts;
    selB.innerHTML = opts;
    selA.value = String(items.length - 1); // earliest
    selB.value = '0'; // latest
    renderVisitComparison();
}

async function renderVisitComparison() {
    const selA = document.getElementById('compareVisitA');
    const selB = document.getElementById('compareVisitB');
    const resBox = document.getElementById('visitComparisonResult');
    const sourceList = filteredHistoryList.length ? filteredHistoryList : latestHistoryList;
    if (!selA || !selB || !resBox || sourceList.length < 2) return;

    const a = sourceList[parseInt(selA.value, 10)] || sourceList[sourceList.length - 1];
    const b = sourceList[parseInt(selB.value, 10)] || sourceList[0];
    const fa = a.normalized_features || {};
    const fb = b.normalized_features || {};

    let deltaRisk = (Number(b.risk_percentage || 0) - Number(a.risk_percentage || 0)).toFixed(2);
    const token = localStorage.getItem('token');
    if (token && a.id && b.id && a.id !== b.id) {
        try {
            const cmpRes = await fetch(`${API_BASE}/predictions/compare`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    'Authorization': `Bearer ${token}`
                },
                body: JSON.stringify({ prediction_ids: [a.id, b.id] })
            });
            if (cmpRes.ok) {
                const cmpData = await cmpRes.json();
                if (typeof cmpData.improvement === 'number') {
                    deltaRisk = cmpData.improvement.toFixed(2);
                }
            }
        } catch (err) {
            console.error('Server compare fallback:', err);
        }
    }

    const deltaBP = Math.round(Number(fb.sysBP || 0) - Number(fa.sysBP || 0));
    const deltaChol = Math.round(Number(fb.totChol || 0) - Number(fa.totChol || 0));
    const deltaBMI = (Number(fb.BMI || 0) - Number(fa.BMI || 0)).toFixed(1);

    const fmtDelta = (val, unit) => `${Number(val) > 0 ? '+' : ''}${val} ${unit}`;

    resBox.innerHTML = `
        <div class="target-tile">
            <span>10-Yr Risk Change</span>
            <strong style="color:${Number(deltaRisk) <= 0 ? 'var(--success)' : 'var(--danger)'}">${fmtDelta(deltaRisk, '%')}</strong>
            <small class="field-hint">${Number(a.risk_percentage || 0).toFixed(1)}% → ${Number(b.risk_percentage || 0).toFixed(1)}%</small>
        </div>
        <div class="target-tile">
            <span>Systolic BP Change</span>
            <strong style="color:${deltaBP <= 0 ? 'var(--success)' : 'var(--danger)'}">${fmtDelta(deltaBP, 'mmHg')}</strong>
            <small class="field-hint">${Math.round(fa.sysBP || 0)} → ${Math.round(fb.sysBP || 0)}</small>
        </div>
        <div class="target-tile">
            <span>Cholesterol Change</span>
            <strong style="color:${deltaChol <= 0 ? 'var(--success)' : 'var(--danger)'}">${fmtDelta(deltaChol, 'mg/dL')}</strong>
            <small class="field-hint">${Math.round(fa.totChol || 0)} → ${Math.round(fb.totChol || 0)}</small>
        </div>
        <div class="target-tile">
            <span>BMI Change</span>
            <strong style="color:${Number(deltaBMI) <= 0 ? 'var(--success)' : 'var(--danger)'}">${fmtDelta(deltaBMI, '')}</strong>
            <small class="field-hint">${Number(fa.BMI || 0).toFixed(1)} → ${Number(fb.BMI || 0).toFixed(1)}</small>
        </div>
    `;
}

async function copyDoctorSummary() {
    if (!lastPredictionResult) return;
    const f = lastPredictionResult.normalized_features || {};
    const ha = lastPredictionResult.heart_age;
    const dv = lastPredictionResult.derived_vitals;
    const lines = [
        `CardioGuard AI Screening Summary`,
        `10-Year CHD Risk: ${Number(lastPredictionResult.risk_percentage || 0).toFixed(2)}% (${String(lastPredictionResult.risk_category || '').toUpperCase()})`,
        ha ? `Estimated Heart Age: ${ha.heart_age} yrs (Actual: ${ha.actual_age} yrs)` : '',
        `Vitals: BP ${Math.round(f.sysBP || 0)}/${Math.round(f.diaBP || 0)} mmHg | Chol ${Math.round(f.totChol || 0)} mg/dL | BMI ${Number(f.BMI || 0).toFixed(1)} | Glucose ${Math.round(f.glucose || 0)} mg/dL | HR ${Math.round(f.heartRate || 0)} bpm`,
        dv ? `Pulse Pressure: ${dv.pulse_pressure} mmHg | MAP: ${dv.map} mmHg` : '',
        `Educational screening only — please review with a licensed physician.`
    ].filter(Boolean).join('\n');

    try {
        await navigator.clipboard.writeText(lines);
        showToast('Summary copied for Doctor / WhatsApp!', 'success');
    } catch {
        showToast('Clipboard blocked by browser.', 'warning');
    }
}

async function copyEmergencySummary() {
    const syms = Array.from(selectedSymptoms);
    const notes = document.getElementById('symptomFreeText')?.value || '';
    const text = `URGENT SYMPTOM SUMMARY\nSymptoms: ${syms.join(', ') || 'See notes'}\nNotes: ${notes}\nAction: Seeking emergency medical evaluation.`;
    try {
        await navigator.clipboard.writeText(text);
        showToast('Urgent symptom summary copied!', 'success');
    } catch {
        showToast('Clipboard blocked by browser.', 'warning');
    }
}

function renderHistoryChart(items) {
    const canvas = document.getElementById('riskHistoryChart');
    if (!canvas || typeof Chart === 'undefined') return;
    if (historyChartInstance) historyChartInstance.destroy();

    const labels = items.length ? items.map((_, i) => `#${i + 1}`) : ['Target Baseline'];
    const values = items.length ? items.map(i => Number(i.risk_percentage || 0)) : [5];

    historyChartInstance = new Chart(canvas.getContext('2d'), {
        type: 'line',
        data: {
            labels,
            datasets: [{
                label: '10-Yr CVD Risk (%)',
                data: values,
                borderColor: '#e11d48',
                backgroundColor: 'rgba(225, 29, 72, 0.14)',
                fill: true,
                tension: 0.35,
                pointRadius: 4
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: { y: { beginAtZero: true, max: 100 } }
        }
    });
}

function renderVitalsCompareChart(latest) {
    const canvas = document.getElementById('vitalsCompareChart');
    if (!canvas || typeof Chart === 'undefined') return;
    if (vitalsChartInstance) vitalsChartInstance.destroy();

    const f = latest?.normalized_features || readPayloadFromPrefix('w');
    vitalsChartInstance = new Chart(canvas.getContext('2d'), {
        type: 'bar',
        data: {
            labels: ['Sys BP', 'Chol', 'BMI x5', 'Pulse'],
            datasets: [
                {
                    label: 'Current',
                    data: [Number(f.sysBP || 120), Number(f.totChol || 200), Number(f.BMI || 25) * 5, Number(f.heartRate || 75)],
                    backgroundColor: 'rgba(225, 29, 72, 0.8)',
                    borderRadius: 6
                },
                {
                    label: 'Healthy Target',
                    data: [118, 180, 22.5 * 5, 70],
                    backgroundColor: 'rgba(37, 99, 235, 0.45)',
                    borderRadius: 6
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: { y: { beginAtZero: true } }
        }
    });
}

function renderHistoryTable(items) {
    const tbody = document.getElementById('historyTableBody');
    if (!tbody) return;
    if (!items.length) {
        tbody.innerHTML = `<tr><td colspan="8" class="field-hint">No predictions recorded yet.</td></tr>`;
        return;
    }
    tbody.innerHTML = items.slice(0, 10).map((item, idx) => {
        const f = item.normalized_features || {};
        const dt = item.created_at ? new Date(item.created_at).toLocaleString() : 'Just now';
        const bp = (f.sysBP && f.diaBP) ? `${Math.round(f.sysBP)}/${Math.round(f.diaBP)}` : '--';
        const pName = item.patient_name || 'Guest Patient';
        return `
            <tr>
                <td class="mono">${idx + 1}</td>
                <td><strong>${escapeHtml(pName)}</strong></td>
                <td>${escapeHtml(dt)}</td>
                <td class="mono"><strong>${Number(item.risk_percentage || 0).toFixed(2)}%</strong></td>
                <td>${escapeHtml(String(item.risk_category || 'low').toUpperCase())}</td>
                <td class="mono">${bp}</td>
                <td class="mono">${f.totChol ? Math.round(f.totChol) : '--'}</td>
                <td class="mono">${f.BMI ? Number(f.BMI).toFixed(1) : '--'}</td>
            </tr>
        `;
    }).join('');
}

const HABIT_ITEMS = [
    { id: 'walk', en: '30-minute brisk walk or aerobic exercise', hi: '30 मिनट तेज चलना या व्यायाम' },
    { id: 'salt', en: 'Low-sodium meal (< 2,300 mg salt today)', hi: 'कम नमक वाला भोजन (2,300 mg से कम)' },
    { id: 'bp', en: 'Measured and logged blood pressure reading', hi: 'ब्लड प्रेशर मापा और नोट किया' },
    { id: 'smoke', en: 'Smoke-free day (0 cigarettes)', hi: 'धूम्रपान-मुक्त दिन (0 सिगरेट)' },
    { id: 'sleep', en: '7–8 hours restorative sleep goal', hi: '7–8 घंटे की अच्छी नींद' }
];

function getHabitState() {
    const todayKey = new Date().toISOString().slice(0, 10);
    const saved = JSON.parse(localStorage.getItem('cvd_habit_tracker') || '{}');
    if (saved.date !== todayKey) {
        return { date: todayKey, done: {} };
    }
    return saved;
}

function renderHabitTracker() {
    const box = document.getElementById('habitChecklistContainer');
    const progText = document.getElementById('habitProgressText');
    const progFill = document.getElementById('habitProgressFill');
    if (!box) return;

    const state = getHabitState();
    let count = 0;
    box.innerHTML = HABIT_ITEMS.map(item => {
        const checked = !!state.done[item.id];
        if (checked) count++;
        const label = currentUILang === 'hi' ? item.hi : item.en;
        return `
            <label class="habit-item ${checked ? 'checked' : ''}">
                <input type="checkbox" ${checked ? 'checked' : ''} onchange="toggleHabit('${item.id}')">
                <span>${escapeHtml(label)}</span>
            </label>
        `;
    }).join('');

    const pct = Math.round((count / HABIT_ITEMS.length) * 100);
    if (progText) progText.textContent = `${count} / ${HABIT_ITEMS.length} (${pct}%)`;
    if (progFill) progFill.style.width = `${pct}%`;
}

function toggleHabit(id) {
    const state = getHabitState();
    state.done[id] = !state.done[id];
    localStorage.setItem('cvd_habit_tracker', JSON.stringify(state));
    renderHabitTracker();
}

function resetHabitsToday() {
    const todayKey = new Date().toISOString().slice(0, 10);
    localStorage.setItem('cvd_habit_tracker', JSON.stringify({ date: todayKey, done: {} }));
    renderHabitTracker();
    showToast('Daily checklist reset', 'info');
}

function exportSessionCsv() {
    const history = JSON.parse(localStorage.getItem(LOCAL_HISTORY_KEY) || '[]');
    if (!history.length) {
        showToast('No predictions in this session yet.', 'warning');
        return;
    }
    const headers = ['Timestamp', 'Risk %', 'Category', 'Age', 'SysBP', 'DiaBP', 'Cholesterol', 'BMI', 'HeartRate', 'Glucose'];
    const rows = history.map(item => {
        const f = item.normalized_features || {};
        return [item.created_at || '', item.risk_percentage ?? '', item.risk_category ?? '', f.age ?? '', f.sysBP ?? '', f.diaBP ?? '', f.totChol ?? '', f.BMI ?? '', f.heartRate ?? '', f.glucose ?? ''].join(',');
    });
    const blob = new Blob([[headers.join(','), ...rows].join('\n')], { type: 'text/csv' });
    const url = window.URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'cardioguard_assessments.csv';
    a.click();
    window.URL.revokeObjectURL(url);
    showToast('CSV exported!', 'success');
}

function clearLocalHistory() {
    localStorage.removeItem(LOCAL_HISTORY_KEY);
    loadDashboard();
    showToast('Session history cleared', 'info');
}
