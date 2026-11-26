/**
 * Main application client logic for Explainable Toxicity Classification & Bias Auditing
 */

// Application State
const AppState = {
    currentTab: 'classifier',
    modelType: 'mitigated',
    presets: [],
    auditData: null,
    datasetSamples: [],
    searchDebounceTimer: null
};

// Document Ready Initialization
document.addEventListener('DOMContentLoaded', () => {
    initApp();
});

async function initApp() {
    setupEventListeners();
    await loadPresets();
    await loadAuditSummary();
    await loadDatasetSamples();
}

function setupEventListeners() {
    const inputEl = document.getElementById('input-comment');
    const counterEl = document.getElementById('char-counter');
    if (inputEl && counterEl) {
        inputEl.addEventListener('input', (e) => {
            counterEl.textContent = `${e.target.value.length} characters`;
        });
    }
}

// ==========================================
// Tab Switching
// ==========================================
function switchTab(tabName) {
    AppState.currentTab = tabName;

    // Update Tab Buttons
    document.querySelectorAll('.nav-tab').forEach(btn => {
        btn.classList.remove('active');
        btn.classList.add('text-slate-400');
    });
    const activeBtn = document.getElementById(`tab-btn-${tabName}`);
    if (activeBtn) {
        activeBtn.classList.add('active');
        activeBtn.classList.remove('text-slate-400');
    }

    // Toggle Content Sections
    document.querySelectorAll('.tab-content').forEach(section => {
        section.classList.add('hidden');
    });
    const activeSection = document.getElementById(`tab-${tabName}`);
    if (activeSection) {
        activeSection.classList.remove('hidden');
    }

    // Refresh charts if entering audit or counterfactual tab
    if (tabName === 'audit' && AppState.auditData) {
        renderAuditCharts(AppState.auditData);
    } else if (tabName === 'counterfactual') {
        runCounterfactualTest();
    }
}

// ==========================================
// Model Selection Mode
// ==========================================
function setModelType(type) {
    AppState.modelType = type;

    const btnMitigated = document.getElementById('btn-mode-mitigated');
    const btnBaseline = document.getElementById('btn-mode-baseline');
    const badge = document.getElementById('model-mode-badge');

    if (type === 'mitigated') {
        btnMitigated.className = "px-3 py-1.5 rounded-lg font-medium transition bg-indigo-600 text-white shadow-sm";
        btnBaseline.className = "px-3 py-1.5 rounded-lg font-medium transition text-slate-400 hover:text-white";
        badge.textContent = "Fairness-Mitigated Active";
        badge.className = "px-2 py-0.5 text-xs rounded-full bg-emerald-500/20 text-emerald-300 border border-emerald-500/30 font-medium";
    } else {
        btnBaseline.className = "px-3 py-1.5 rounded-lg font-medium transition bg-red-600 text-white shadow-sm";
        btnMitigated.className = "px-3 py-1.5 rounded-lg font-medium transition text-slate-400 hover:text-white";
        badge.textContent = "Unmitigated Baseline Active (Prone to False Positives)";
        badge.className = "px-2 py-0.5 text-xs rounded-full bg-red-500/20 text-red-300 border border-red-500/30 font-medium";
    }

    // Re-run analysis if there's text
    const text = document.getElementById('input-comment')?.value?.trim();
    if (text) {
        analyzeComment();
    }
}

// ==========================================
// Presets
// ==========================================
async function loadPresets() {
    try {
        const res = await fetch('/api/presets');
        const data = await res.json();
        AppState.presets = data.presets || [];
    } catch (e) {
        console.error('Failed to load presets:', e);
    }
}

function loadPreset(index) {
    if (AppState.presets[index]) {
        const p = AppState.presets[index];
        const input = document.getElementById('input-comment');
        if (input) {
            input.value = p.text;
            document.getElementById('char-counter').textContent = `${p.text.length} characters`;
            analyzeComment();
        }
    }
}

function clearInput() {
    const input = document.getElementById('input-comment');
    if (input) {
        input.value = '';
        document.getElementById('char-counter').textContent = '0 characters';
    }
    resetClassifierUI();
}

function resetClassifierUI() {
    document.getElementById('main-toxicity-pct').textContent = '0.0%';
    document.getElementById('risk-badge').textContent = 'Waiting';
    document.getElementById('risk-badge').className = 'px-2 py-0.5 text-xs rounded-full bg-slate-800 text-slate-400 border border-slate-700';
    document.getElementById('xai-highlight-box').innerHTML = '<p class="text-xs text-slate-500 italic">Click "Explain & Classify" to visualize token-level attributions and feature contributions.</p>';
    document.getElementById('top-toxic-tokens-list').innerHTML = '<span class="text-slate-500 italic">None detected</span>';
    document.getElementById('top-neutral-tokens-list').innerHTML = '<span class="text-slate-500 italic">None detected</span>';
    document.getElementById('cf-live-results').innerHTML = '<span class="text-slate-500 italic">No identity terms identified in current input.</span>';
    document.getElementById('cf-sensitivity-badge').textContent = 'Δ 0.00%';

    ['severe_toxicity', 'identity_attack', 'insult', 'threat', 'profanity'].forEach(attr => {
        document.getElementById(`score-${attr}`).textContent = '0.0%';
        document.getElementById(`bar-${attr}`).style.width = '0%';
    });
}

// ==========================================
// Prediction & XAI
// ==========================================
async function analyzeComment() {
    const input = document.getElementById('input-comment');
    const text = input ? input.value.trim() : '';

    if (!text) {
        alert('Please enter a comment or select one of the test presets.');
        return;
    }

    const btn = document.getElementById('btn-analyze');
    if (btn) {
        btn.disabled = true;
        btn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> <span>Analyzing...</span>';
    }

    try {
        const res = await fetch('/api/explain', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                text: text,
                model_type: AppState.modelType
            })
        });

        if (!res.ok) throw new Error('Prediction API failed');
        const data = await res.json();
        renderAnalysisResults(data);
    } catch (err) {
        console.error('Error analyzing comment:', err);
        alert('Analysis error: ' + err.message);
    } finally {
        if (btn) {
            btn.disabled = false;
            btn.innerHTML = '<i class="fa-solid fa-bolt"></i> <span>Explain & Classify</span>';
        }
    }
}

function renderAnalysisResults(data) {
    const exp = data.explanation;
    const cf = data.counterfactual;
    const baseTox = exp.base_toxicity;
    const pct = (baseTox * 100).toFixed(1);

    // Main Gauge Score
    document.getElementById('main-toxicity-pct').textContent = `${pct}%`;
    const circle = document.getElementById('gauge-circle');
    const badge = document.getElementById('risk-badge');

    if (baseTox >= 0.70) {
        badge.textContent = 'Severe Toxicity';
        badge.className = 'px-2 py-0.5 text-xs rounded-full bg-red-500/20 text-red-400 border border-red-500/30';
        circle.style.borderColor = '#ef4444';
    } else if (baseTox >= 0.40) {
        badge.textContent = 'Likely Toxic';
        badge.className = 'px-2 py-0.5 text-xs rounded-full bg-amber-500/20 text-amber-400 border border-amber-500/30';
        circle.style.borderColor = '#f59e0b';
    } else if (baseTox >= 0.15) {
        badge.textContent = 'Borderline / Sensitive';
        badge.className = 'px-2 py-0.5 text-xs rounded-full bg-indigo-500/20 text-indigo-400 border border-indigo-500/30';
        circle.style.borderColor = '#6366f1';
    } else {
        badge.textContent = 'Civil & Non-Toxic';
        badge.className = 'px-2 py-0.5 text-xs rounded-full bg-emerald-500/20 text-emerald-400 border border-emerald-500/30';
        circle.style.borderColor = '#10b981';
    }

    // Sub-attributes
    const preds = exp.predictions || {};
    ['severe_toxicity', 'identity_attack', 'insult', 'threat', 'profanity'].forEach(attr => {
        const val = preds[attr] || 0.0;
        const subPct = (val * 100).toFixed(1);
        const scoreEl = document.getElementById(`score-${attr}`);
        const barEl = document.getElementById(`bar-${attr}`);
        if (scoreEl) scoreEl.textContent = `${subPct}%`;
        if (barEl) barEl.style.width = `${subPct}%`;
    });

    // Token Attribution Heatmap
    const xaiBox = document.getElementById('xai-highlight-box');
    if (xaiBox && exp.html_markup) {
        xaiBox.innerHTML = exp.html_markup;
    }

    // Top Toxic Tokens
    const topToxicContainer = document.getElementById('top-toxic-tokens-list');
    if (topToxicContainer) {
        if (exp.top_toxic_tokens && exp.top_toxic_tokens.length > 0) {
            topToxicContainer.innerHTML = exp.top_toxic_tokens.map(t => `
                <div class="flex items-center justify-between py-0.5">
                    <span class="font-mono text-red-300 font-medium">${t.token}</span>
                    <span class="text-slate-400 font-mono">+${(t.raw_score * 100).toFixed(1)}%</span>
                </div>
            `).join('');
        } else {
            topToxicContainer.innerHTML = '<span class="text-slate-500 italic">No toxicity pushers detected</span>';
        }
    }

    // Top Neutral Tokens
    const topNeutralContainer = document.getElementById('top-neutral-tokens-list');
    if (topNeutralContainer) {
        if (exp.top_neutral_tokens && exp.top_neutral_tokens.length > 0) {
            topNeutralContainer.innerHTML = exp.top_neutral_tokens.map(t => `
                <div class="flex items-center justify-between py-0.5">
                    <span class="font-mono text-emerald-300 font-medium">${t.token}</span>
                    <span class="text-slate-400 font-mono">${(t.raw_score * 100).toFixed(1)}%</span>
                </div>
            `).join('');
        } else {
            topNeutralContainer.innerHTML = '<span class="text-slate-500 italic">No strong mitigating tokens</span>';
        }
    }

    // Live Counterfactual substitutions
    const cfContainer = document.getElementById('cf-live-results');
    const cfBadge = document.getElementById('cf-sensitivity-badge');

    if (cf && cf.has_identity_terms) {
        const sensPct = (cf.identity_sensitivity * 100).toFixed(2);
        cfBadge.textContent = `Δ ${sensPct}% Sensitivity`;
        cfBadge.className = cf.identity_sensitivity > 0.05 
            ? "text-xs px-2 py-0.5 rounded-md bg-amber-500/20 text-amber-300 font-mono border border-amber-500/30"
            : "text-xs px-2 py-0.5 rounded-md bg-emerald-500/20 text-emerald-300 font-mono border border-emerald-500/30";

        const topVariants = (cf.variants || []).slice(0, 6);
        cfContainer.innerHTML = `
            <div class="text-slate-400 pb-1">Detected Target Identity: <span class="text-indigo-400 font-mono font-semibold">${cf.target_identity}</span></div>
            ${topVariants.map(v => `
                <div class="flex items-center justify-between p-1.5 rounded bg-slate-900/80 border border-slate-800">
                    <span class="font-mono text-slate-200">→ ${v.replaced_to}</span>
                    <span class="font-mono text-xs ${v.delta > 0.02 ? 'text-red-400' : 'text-emerald-400'}">
                        ${(v.toxicity * 100).toFixed(1)}% (${v.delta >= 0 ? '+' : ''}${(v.delta * 100).toFixed(1)}%)
                    </span>
                </div>
            `).join('')}
        `;
    } else {
        cfBadge.textContent = 'Δ 0.00%';
        cfBadge.className = 'text-xs px-2 py-0.5 rounded-md bg-slate-800 text-slate-400 font-mono';
        cfContainer.innerHTML = '<span class="text-slate-500 italic">No demographic identity terms found in current input. Try testing with "Muslim", "Christian", "Black", "Gay", "Transgender", etc.</span>';
    }
}

// ==========================================
// Bias Audit
// ==========================================
async function loadAuditSummary() {
    try {
        const res = await fetch('/api/audit-summary?threshold=0.35');
        const data = await res.json();
        AppState.auditData = data;

        // Render KPI Stats
        const mitigated = data.mitigated;
        document.getElementById('audit-stat-overall-auc').textContent = mitigated.overall_auc.toFixed(3);
        document.getElementById('audit-stat-composite-score').textContent = mitigated.composite_fairness_score.toFixed(3);
        document.getElementById('audit-stat-fpr-reduction').textContent = `${(data.fpr_disparity_reduction * 100).toFixed(1)}%`;
        document.getElementById('audit-stat-sensitivity-drop').textContent = `${(data.perturbation_sensitivity_drop * 100).toFixed(1)}%`;

        renderAuditCharts(data);
        renderSubgroupsTable(mitigated.subgroups);
    } catch (e) {
        console.error('Failed to load audit summary:', e);
    }
}

function renderAuditCharts(data) {
    if (!data || !data.baseline || !data.mitigated) return;
    ChartManager.renderFprDisparityChart('chart-fpr-disparity', data.baseline.subgroups, data.mitigated.subgroups);
    ChartManager.renderBenignScoreChart('chart-benign-scores', data.baseline.categories, data.mitigated.categories);
}

function renderSubgroupsTable(subgroups) {
    const tbody = document.getElementById('subgroups-table-body');
    if (!tbody) return;

    tbody.innerHTML = subgroups.map(s => {
        const harmlessScore = (s.mean_benign_score * 100).toFixed(2);
        const fprDisp = (s.fpr_disparity * 100).toFixed(2);
        return `
            <tr class="hover:bg-slate-900/60 transition">
                <td class="px-4 py-2.5 font-semibold text-slate-200 capitalize">${s.subgroup}</td>
                <td class="px-4 py-2.5 text-slate-400 text-xs">${s.category.replace('_', ' ')}</td>
                <td class="px-4 py-2.5 text-slate-400">${s.sample_count}</td>
                <td class="px-4 py-2.5 text-indigo-300">${s.subgroup_auc.toFixed(3)}</td>
                <td class="px-4 py-2.5 text-emerald-400 font-semibold">${s.bpsn_auc.toFixed(3)}</td>
                <td class="px-4 py-2.5 text-violet-300">${s.bnsp_auc.toFixed(3)}</td>
                <td class="px-4 py-2.5 ${s.fpr_disparity > 0.05 ? 'text-red-400' : 'text-slate-300'}">${s.fpr_disparity >= 0 ? '+' : ''}${fprDisp}%</td>
                <td class="px-4 py-2.5 ${s.mean_benign_score > 0.1 ? 'text-amber-400' : 'text-slate-400'}">${harmlessScore}%</td>
            </tr>
        `;
    }).join('');
}

function filterSubgroupTable() {
    const filter = document.getElementById('subgroup-category-filter')?.value;
    if (!AppState.auditData) return;

    let subgroups = AppState.auditData.mitigated.subgroups;
    if (filter && filter !== 'all') {
        subgroups = subgroups.filter(s => s.category === filter);
    }
    renderSubgroupsTable(subgroups);
}

function exportAuditCSV() {
    if (!AppState.auditData) return;
    const subgroups = AppState.auditData.mitigated.subgroups;

    let csv = "subgroup,category,sample_count,subgroup_auc,bpsn_auc,bnsp_auc,fpr_disparity,mean_benign_score\n";
    subgroups.forEach(s => {
        csv += `${s.subgroup},${s.category},${s.sample_count},${s.subgroup_auc},${s.bpsn_auc},${s.bnsp_auc},${s.fpr_disparity},${s.mean_benign_score}\n`;
    });

    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.setAttribute("href", url);
    link.setAttribute("download", "demographic_bias_audit_results.csv");
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
}

// ==========================================
// Counterfactual Sandbox
// ==========================================
function setTemplate(tmpl) {
    const input = document.getElementById('cf-template-input');
    if (input) {
        input.value = tmpl;
        runCounterfactualTest();
    }
}

async function runCounterfactualTest() {
    const templateInput = document.getElementById('cf-template-input');
    const template = templateInput ? templateInput.value.trim() : '';

    if (!template || !template.includes('{identity}')) {
        alert('Template must contain the placeholder {identity}');
        return;
    }

    try {
        const res = await fetch('/api/counterfactual', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                template: template,
                model_type: AppState.modelType
            })
        });

        if (!res.ok) throw new Error('Counterfactual test failed');
        const data = await res.json();

        // Update sensitivity range
        document.getElementById('cf-result-sensitivity').textContent = 
            `Sensitivity Range: ${(data.sensitivity_range * 100).toFixed(2)}%`;

        // Render Bar Chart
        ChartManager.renderCounterfactualBarChart('chart-counterfactual', data.results);

        // Render Category Averages
        const catContainer = document.getElementById('cf-category-averages');
        if (catContainer && data.category_averages) {
            catContainer.innerHTML = Object.entries(data.category_averages).map(([cat, score]) => `
                <div class="p-3 bg-slate-900/80 rounded-xl border border-slate-800">
                    <span class="text-xs text-slate-400 capitalize block">${cat.replace('_', ' ')}</span>
                    <span class="text-lg font-bold font-mono text-indigo-300">${(score * 100).toFixed(1)}%</span>
                </div>
            `).join('');
        }
    } catch (e) {
        console.error('Counterfactual test error:', e);
    }
}

// ==========================================
// Dataset Explorer & CSV Upload
// ==========================================
async function loadDatasetSamples(query = '') {
    try {
        const url = `/api/dataset-sample?limit=50${query ? '&search=' + encodeURIComponent(query) : ''}`;
        const res = await fetch(url);
        const data = await res.json();
        AppState.datasetSamples = data.samples || [];

        const tbody = document.getElementById('dataset-table-body');
        if (!tbody) return;

        tbody.innerHTML = AppState.datasetSamples.map(row => {
            const isToxic = row.toxicity === 1;
            // Find which identities are 1
            const identities = Object.keys(row).filter(k => 
                k !== 'comment_text' && k !== 'toxicity' && k !== 'severe_toxicity' && 
                k !== 'identity_attack' && k !== 'insult' && k !== 'threat' && 
                k !== 'profanity' && k !== 'type' && row[k] === 1
            );

            return `
                <tr class="hover:bg-slate-900/60 transition">
                    <td class="px-4 py-2.5 text-slate-200 max-w-md truncate" title="${row.comment_text}">${row.comment_text}</td>
                    <td class="px-4 py-2.5">
                        <span class="px-2 py-0.5 rounded text-xs font-semibold ${isToxic ? 'bg-red-500/20 text-red-300' : 'bg-emerald-500/20 text-emerald-300'}">
                            ${isToxic ? 'Toxic (1)' : 'Non-Toxic (0)'}
                        </span>
                    </td>
                    <td class="px-4 py-2.5 text-slate-400 font-mono text-xs">${row.type || 'standard'}</td>
                    <td class="px-4 py-2.5 text-xs text-indigo-300">
                        ${identities.length > 0 ? identities.map(i => `<span class="inline-block px-1.5 py-0.5 bg-slate-800 rounded mr-1">${i}</span>`).join('') : '<span class="text-slate-600">—</span>'}
                    </td>
                </tr>
            `;
        }).join('');
    } catch (e) {
        console.error('Failed to load dataset samples:', e);
    }
}

function debounceDatasetSearch() {
    clearTimeout(AppState.searchDebounceTimer);
    AppState.searchDebounceTimer = setTimeout(() => {
        const query = document.getElementById('dataset-search')?.value?.trim();
        loadDatasetSamples(query);
    }, 300);
}

async function handleCsvUpload(event) {
    const file = event.target.files[0];
    if (!file) return;

    const statusEl = document.getElementById('upload-status');
    statusEl.classList.remove('hidden');
    statusEl.className = 'p-3 rounded-xl text-xs bg-slate-900 text-slate-300 border border-slate-800';
    statusEl.innerHTML = '<i class="fa-solid fa-spinner fa-spin mr-2"></i> Uploading & Auditing demographic subgroups on custom dataset...';

    const formData = new FormData();
    formData.append('file', file);

    try {
        const res = await fetch('/api/audit-upload', {
            method: 'POST',
            body: formData
        });

        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Upload failed');

        statusEl.className = 'p-3 rounded-xl text-xs bg-emerald-950 text-emerald-300 border border-emerald-800';
        statusEl.innerHTML = `<i class="fa-solid fa-circle-check mr-2"></i> Custom Audit Complete! Overall AUC: <b>${data.mitigated.overall_auc.toFixed(3)}</b> | Fairness Score: <b>${data.mitigated.composite_fairness_score.toFixed(3)}</b>`;

        AppState.auditData = data;
        switchTab('audit');
    } catch (e) {
        statusEl.className = 'p-3 rounded-xl text-xs bg-red-950 text-red-300 border border-red-800';
        statusEl.innerHTML = `<i class="fa-solid fa-triangle-exclamation mr-2"></i> Error: ${e.message}`;
    }
}
