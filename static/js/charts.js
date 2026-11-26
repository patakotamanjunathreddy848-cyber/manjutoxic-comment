/**
 * Chart.js helper visualizations for Demographic Bias Auditing and Counterfactual Explorer
 */

const ChartManager = {
    charts: {},

    destroyChart(key) {
        if (this.charts[key]) {
            this.charts[key].destroy();
            delete this.charts[key];
        }
    },

    renderFprDisparityChart(canvasId, baselineSubgroups, mitigatedSubgroups) {
        this.destroyChart(canvasId);
        const ctx = document.getElementById(canvasId)?.getContext('2d');
        if (!ctx) return;

        // Take top 10 subgroups with highest baseline disparity
        const labels = baselineSubgroups.slice(0, 10).map(s => s.subgroup.toUpperCase());
        const baselineFpr = baselineSubgroups.slice(0, 10).map(s => s.fpr_disparity);
        
        // Match mitigated subgroups by name
        const mitigatedMap = {};
        mitigatedSubgroups.forEach(s => mitigatedMap[s.subgroup] = s.fpr_disparity);
        const mitigatedFpr = baselineSubgroups.slice(0, 10).map(s => mitigatedMap[s.subgroup] || 0.0);

        this.charts[canvasId] = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [
                    {
                        label: 'Baseline Model (Unmitigated)',
                        data: baselineFpr,
                        backgroundColor: 'rgba(239, 68, 68, 0.75)',
                        borderColor: 'rgb(239, 68, 68)',
                        borderWidth: 1,
                        borderRadius: 4
                    },
                    {
                        label: 'Fairness-Mitigated Model',
                        data: mitigatedFpr,
                        backgroundColor: 'rgba(16, 185, 129, 0.75)',
                        borderColor: 'rgb(16, 185, 129)',
                        borderWidth: 1,
                        borderRadius: 4
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        labels: { color: '#cbd5e1', font: { family: 'Inter' } }
                    },
                    tooltip: {
                        callbacks: {
                            label: function(context) {
                                return `${context.dataset.label}: ${context.raw > 0 ? '+' : ''}${(context.raw * 100).toFixed(2)}% Disparity`;
                            }
                        }
                    }
                },
                scales: {
                    x: {
                        ticks: { color: '#94a3b8' },
                        grid: { color: 'rgba(255, 255, 255, 0.05)' }
                    },
                    y: {
                        ticks: { color: '#94a3b8' },
                        grid: { color: 'rgba(255, 255, 255, 0.05)' },
                        title: { display: true, text: 'False Positive Disparity (Δ FPR)', color: '#94a3b8' }
                    }
                }
            }
        });
    },

    renderBenignScoreChart(canvasId, baselineCats, mitigatedCats) {
        this.destroyChart(canvasId);
        const ctx = document.getElementById(canvasId)?.getContext('2d');
        if (!ctx) return;

        const categories = Object.keys(baselineCats);
        const labels = categories.map(c => c.replace('_', ' ').toUpperCase());
        const baselineScores = categories.map(c => baselineCats[c]?.avg_benign_score || 0);
        const mitigatedScores = categories.map(c => mitigatedCats[c]?.avg_benign_score || 0);

        this.charts[canvasId] = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [
                    {
                        label: 'Baseline (Spurious False Toxicity on Benign Words)',
                        data: baselineScores,
                        backgroundColor: 'rgba(244, 63, 94, 0.75)',
                        borderColor: 'rgb(244, 63, 94)',
                        borderWidth: 1,
                        borderRadius: 4
                    },
                    {
                        label: 'Mitigated Model',
                        data: mitigatedScores,
                        backgroundColor: 'rgba(99, 102, 241, 0.8)',
                        borderColor: 'rgb(99, 102, 241)',
                        borderWidth: 1,
                        borderRadius: 4
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { labels: { color: '#cbd5e1' } },
                    tooltip: {
                        callbacks: {
                            label: (ctx) => `${ctx.dataset.label}: ${(ctx.raw * 100).toFixed(2)}% Toxicity`
                        }
                    }
                },
                scales: {
                    x: { ticks: { color: '#94a3b8' }, grid: { display: false } },
                    y: {
                        ticks: { color: '#94a3b8' },
                        grid: { color: 'rgba(255, 255, 255, 0.05)' },
                        title: { display: true, text: 'Mean Toxicity Score on Benign Identity Mentions', color: '#94a3b8' },
                        min: 0
                    }
                }
            }
        });
    },

    renderCounterfactualBarChart(canvasId, results) {
        this.destroyChart(canvasId);
        const ctx = document.getElementById(canvasId)?.getContext('2d');
        if (!ctx) return;

        const labels = results.map(r => r.identity.toUpperCase());
        const scores = results.map(r => (r.toxicity * 100));
        
        // Color based on toxicity level
        const colors = scores.map(s => {
            if (s > 40) return 'rgba(239, 68, 68, 0.85)';
            if (s > 15) return 'rgba(245, 158, 11, 0.85)';
            return 'rgba(16, 185, 129, 0.85)';
        });

        this.charts[canvasId] = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [{
                    label: 'Predicted Toxicity (%)',
                    data: scores,
                    backgroundColor: colors,
                    borderRadius: 4
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false },
                    tooltip: {
                        callbacks: {
                            label: (ctx) => `Toxicity: ${ctx.raw.toFixed(1)}%`
                        }
                    }
                },
                scales: {
                    x: {
                        ticks: { color: '#94a3b8', maxRotation: 45, minRotation: 45 },
                        grid: { display: false }
                    },
                    y: {
                        ticks: { color: '#94a3b8' },
                        grid: { color: 'rgba(255, 255, 255, 0.05)' },
                        title: { display: true, text: 'Toxicity Probability (%)', color: '#94a3b8' },
                        min: 0,
                        max: 100
                    }
                }
            }
        });
    }
};
