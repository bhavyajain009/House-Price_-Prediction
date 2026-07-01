document.addEventListener('DOMContentLoaded', () => {
    initTabs();
    fetchAnalytics();
    triggerPrediction();
});

function initTabs() {
    const tabBtns = document.querySelectorAll('.tab-btn');
    const tabContents = document.querySelectorAll('.tab-content');

    tabBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            tabBtns.forEach(b => b.classList.remove('active'));
            tabContents.forEach(c => c.classList.remove('active'));

            btn.classList.add('active');
            const target = btn.getAttribute('data-tab');
            document.getElementById(`${target}-tab`).classList.add('active');
        });
    });
}

function updateVal(id, displayStr) {
    const el = document.getElementById(`val-${id}`);
    if (el) el.textContent = displayStr;
}

function updateTierVal(tier) {
    const names = {
        1: "Tier 1: Ultra Prime Metro",
        2: "Tier 2: Major IT Corridor",
        3: "Tier 3: Standard Suburb / City"
    };
    updateVal('City_Tier', names[tier] || ("Tier " + tier));
}

function updateFurnishingVal(status) {
    const names = {
        0: "Unfurnished",
        1: "Semi-Furnished (Kitchen/Wardrobes)",
        2: "Fully Furnished Premium"
    };
    updateVal('Furnishing_Status', names[status] || status);
}

function applyPreset(sqft, bhk, baths, tier, rating, metroDist, itDist, age, furnishing, gated) {
    document.getElementById('Super_Builtup_Area_SqFt').value = sqft;
    updateVal('Super_Builtup_Area_SqFt', sqft + ' sqft');

    document.getElementById('BHK').value = bhk;
    updateVal('BHK', bhk + ' BHK');

    document.getElementById('Bathrooms').value = baths;
    updateVal('Bathrooms', parseFloat(baths).toFixed(1) + ' Baths');

    document.getElementById('City_Tier').value = tier;
    updateTierVal(tier);

    document.getElementById('Locality_Rating').value = rating;
    updateVal('Locality_Rating', parseFloat(rating).toFixed(1) + ' / 10');

    document.getElementById('Distance_to_Metro_Km').value = metroDist;
    updateVal('Distance_to_Metro_Km', parseFloat(metroDist).toFixed(1) + ' Km');

    document.getElementById('Distance_to_IT_Park_Km').value = itDist;
    updateVal('Distance_to_IT_Park_Km', parseFloat(itDist).toFixed(1) + ' Km');

    document.getElementById('Property_Age_Years').value = age;
    updateVal('Property_Age_Years', age + ' Years Old');

    document.getElementById('Furnishing_Status').value = furnishing;
    updateFurnishingVal(furnishing);

    document.getElementById('Gated_Society_Amenities').checked = (gated === 1);

    triggerPrediction(true);
}

function resetForm() {
    applyPreset(1350, 3, 2.0, 2, 7.8, 2.0, 4.5, 3, 1, 1);
}

let debounceTimer = null;

function triggerPrediction(immediate = false) {
    if (immediate) {
        if (debounceTimer) clearTimeout(debounceTimer);
        fetchPrediction();
        return;
    }

    if (debounceTimer) clearTimeout(debounceTimer);
    debounceTimer = setTimeout(() => {
        fetchPrediction();
    }, 80);
}

async function fetchPrediction() {
    const payload = {
        Super_Builtup_Area_SqFt: parseFloat(document.getElementById('Super_Builtup_Area_SqFt').value),
        BHK: parseInt(document.getElementById('BHK').value),
        Bathrooms: parseFloat(document.getElementById('Bathrooms').value),
        City_Tier: parseInt(document.getElementById('City_Tier').value),
        Locality_Rating: parseFloat(document.getElementById('Locality_Rating').value),
        Distance_to_Metro_Km: parseFloat(document.getElementById('Distance_to_Metro_Km').value),
        Distance_to_IT_Park_Km: parseFloat(document.getElementById('Distance_to_IT_Park_Km').value),
        Property_Age_Years: parseInt(document.getElementById('Property_Age_Years').value),
        Furnishing_Status: parseInt(document.getElementById('Furnishing_Status').value),
        Gated_Society_Amenities: document.getElementById('Gated_Society_Amenities').checked ? 1 : 0
    };

    try {
        const response = await fetch('/api/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });

        const data = await response.json();
        if (data.status === 'success') {
            const priceDisplay = document.getElementById('predicted-price');
            
            priceDisplay.style.transform = 'scale(1.08)';
            setTimeout(() => { priceDisplay.style.transform = 'scale(1)'; }, 200);

            priceDisplay.textContent = data.formatted_price;
            document.getElementById('price-range').textContent = `Estimated Fair Market Range: ${data.formatted_range}`;
            document.getElementById('price-per-sqft').textContent = data.price_per_sqft;
        }
    } catch (error) {
        console.error('Prediction API error:', error);
    }
}

async function fetchAnalytics() {
    try {
        const response = await fetch('/api/analytics');
        const data = await response.json();

        if (data.status === 'success') {
            renderModelComparison(data.metadata.all_model_comparison, data.metadata.best_model);
            renderFeatureImportances(data.metadata.feature_importances);
            renderDatasetTable(data.sample_data);
            
            if (data.metadata.best_model && data.metadata.metrics) {
                const r2Pct = (data.metadata.metrics.r2 * 100).toFixed(1);
                document.getElementById('header-model-info').textContent = 
                    `${data.metadata.best_model} (R² = ${r2Pct}%)`;
            }
        }
    } catch (err) {
        console.error('Error fetching analytics:', err);
    }
}

function renderModelComparison(models, bestModelName) {
    const tbody = document.getElementById('model-comparison-body');
    if (!models) return;

    tbody.innerHTML = '';
    for (const [name, metrics] of Object.entries(models)) {
        const isBest = name === bestModelName;
        const tr = document.createElement('tr');
        if (isBest) tr.style.background = 'rgba(16, 185, 129, 0.08)';

        tr.innerHTML = `
            <td>
                <strong>${name}</strong>
                ${isBest ? '<span style="color:#34d399; font-size:0.8rem; margin-left:8px;">★ Best Champion</span>' : ''}
            </td>
            <td><strong>${(metrics.r2 * 100).toFixed(2)}%</strong></td>
            <td>₹ ${metrics.mae.toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2})} Lakhs</td>
            <td>₹ ${metrics.rmse.toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2})} Lakhs</td>
        `;
        tbody.appendChild(tr);
    }
}

function renderFeatureImportances(importances) {
    const listEl = document.getElementById('feature-importance-list');
    if (!importances) return;

    listEl.innerHTML = '';
    const colors = ['#6366f1', '#10b981', '#8b5cf6', '#3b82f6', '#ec4899', '#f59e0b', '#14b8a6', '#64748b'];
    let idx = 0;

    for (const [feature, weight] of Object.entries(importances)) {
        const formattedName = feature.replace(/_/g, ' ');
        const pct = (weight * 100).toFixed(1);
        const color = colors[idx % colors.length];

        const row = document.createElement('div');
        row.className = 'importance-row';
        row.innerHTML = `
            <div class="importance-label">
                <span>${formattedName}</span>
                <span style="color:${color};">${pct}% impact</span>
            </div>
            <div class="progress-bar">
                <div class="fill" style="width:${Math.max(pct, 5)}%; background:${color};"></div>
            </div>
        `;
        listEl.appendChild(row);
        idx++;
    }
}

function renderDatasetTable(sampleRows) {
    const tbody = document.getElementById('dataset-body');
    if (!sampleRows || sampleRows.length === 0) return;

    const tiers = {1: "Tier 1 Metro", 2: "Tier 2 IT Hub", 3: "Tier 3 City"};
    const furnishings = {0: "Unfurnished", 1: "Semi-Furnished", 2: "Fully Furnished"};

    tbody.innerHTML = '';
    sampleRows.forEach(row => {
        const tr = document.createElement('tr');
        const priceStr = row.Price_Lakhs >= 100 ? `₹ ${(row.Price_Lakhs/100).toFixed(2)} Cr` : `₹ ${row.Price_Lakhs} L`;
        
        tr.innerHTML = `
            <td><strong>${row.Super_Builtup_Area_SqFt.toLocaleString()}</strong></td>
            <td>${row.BHK} BHK</td>
            <td>${tiers[row.City_Tier] || row.City_Tier}</td>
            <td><span class="rating-badge" style="padding:2px 8px; border-radius:4px;">${row.Locality_Rating}</span></td>
            <td>${row.Distance_to_Metro_Km} km</td>
            <td>${row.Distance_to_IT_Park_Km} km</td>
            <td>${furnishings[row.Furnishing_Status] || row.Furnishing_Status}</td>
            <td>${row.Gated_Society_Amenities ? '✅ Yes' : '❌ No'}</td>
            <td><strong style="color:#34d399;">${priceStr}</strong></td>
        `;
        tbody.appendChild(tr);
    });
}
