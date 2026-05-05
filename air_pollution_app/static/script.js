// The core pollutants expected from the backend ordered nicely
const expectedPollutants = ['PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'O3'];

function showLoader() {
    const btn = document.getElementById('predict-btn');
    const btn2 = document.getElementById('real-predict-btn');
    const loader = document.getElementById('loader');
    const resultsContainer = document.getElementById('results');
    const placeholder = document.getElementById('placeholder');
    const errorBox = document.getElementById('error-box');

    // Make sure Button is disabled visually internally
    if (btn) btn.disabled = true;
    if (btn2) btn2.disabled = true;
    errorBox.style.display = 'none';
    placeholder.style.display = 'none';
    
    // Fade out previous cards
    resultsContainer.classList.remove('visible');
    const previewSection = document.getElementById('preview-section');
    if (previewSection) {
        previewSection.style.display = 'none';
        previewSection.innerHTML = '';
    }

    // Delay showing loader slightly to wait for DOM fade transition 
    setTimeout(() => {
        loader.style.display = 'flex';
        // Clear inner HTML of old results so DOM gets cleaned
        resultsContainer.innerHTML = '';
    }, 200);
}

function hideLoader() {
    const btn = document.getElementById('predict-btn');
    const btn2 = document.getElementById('real-predict-btn');
    const loader = document.getElementById('loader');
    
    loader.style.display = 'none';
    if (btn) btn.disabled = false;
    if (btn2) btn2.disabled = false;
}

async function fetchPredictions(endpoint = '/predict') {
    const resultsContainer = document.getElementById('results');
    const errorBox = document.getElementById('error-box');

    // UI Feedback Start
    showLoader();
    
    try {
        // Calling Backend API securely 
        const response = await fetch(endpoint);
        const data = await response.json();
        
        if (!response.ok || !data.success) {
            throw new Error(data.error || `HTTP error! status: ${response.status}`);
        }
        
        // Brief artificial delay strictly to show off the beautiful loader animation natively
        await new Promise(resolve => setTimeout(resolve, 800));
        
        if (data.success && data.prediction) {
            renderResults(data.prediction, resultsContainer);
            
            // Check if backend bundled metadata alongside raw outputs
            if (data.data_preview && data.metadata) {
                renderDataPreview(data.metadata, data.data_preview);
            }
        } else if (data.error) {
            throw new Error(data.error);
        } else {
            throw new Error("Invalid response format received from server.");
        }

    } catch (error) {
        console.error('API Fetch Error:', error);
        errorBox.innerText = `Failed to fetch predictions. ${error.message}`;
        errorBox.style.display = 'block';
    } finally {
        // Ensure UI buttons return independently of API resolution
        hideLoader();
    }
}

function renderResults(predictions, container) {
    // Empty out cards proactively
    container.innerHTML = '';
    
    // Sort array by expected arrangement and execute rendering asynchronously
    expectedPollutants.forEach((key, index) => {
        if (predictions[key]) {
            const info = predictions[key];
            const card = buildCardHTML(key, info);
            
            // Add staggered delay hooks
            card.style.animationDelay = `${index * 0.08}s`;
            container.appendChild(card);
        }
    });

    // Pick up extra unknown pollutants dynamically scaling up the array processing
    Object.keys(predictions).forEach(key => {
        if (!expectedPollutants.includes(key) && key !== 'AOD') {
            const info = predictions[key];
            const card = buildCardHTML(key, info);
            container.appendChild(card);
        }
    });

    // Make the parent visible dynamically to fire up CSS
    setTimeout(() => {
        if (container.innerHTML.trim() !== '') {
            container.classList.add('visible');
        }
    }, 50);
}

const colorCodeMap = {
    'green': '#10b981',
    'light green': '#84cc16',
    'yellow': '#eab308',
    'orange': '#f97316',
    'red': '#ef4444',
    'maroon': '#9f1239',
    'grey': '#94a3b8'
};

function buildCardHTML(name, info) {
    // Create new structural DOM element dynamically mapped
    const cardEl = document.createElement('div');
    cardEl.className = `card animate-card`;
    
    // Formatting variables gracefully 
    const displayValue = info.value !== null && info.value !== undefined ? `${info.value} ${info.unit}` : '--';
    const displayLevel = info.aqi || 'Unknown';
    
    const rawColorStr = (info.color || 'Grey').toLowerCase();
    const hexColor = colorCodeMap[rawColorStr] || '#94a3b8';

    // Apply dynamic color styling
    cardEl.style.borderTopColor = hexColor;

    cardEl.innerHTML = `
        <div class="pollutant-name">${name}</div>
        <div class="pollutant-value" style="display: flex; flex-direction: column; line-height: 1.1;">
            <div>${displayValue}</div>
        </div>
        <div class="pollutant-level" style="color: ${hexColor}; background-color: ${hexColor}26;">
            <span style="display:inline-block; width:8px; height:8px; border-radius:50%; background-color:${hexColor}; margin-right:6px;"></span>
            ${displayLevel}
        </div>
    `;
    
    return cardEl;
}

function renderDataPreview(metadata, dataPreview) {
    const section = document.getElementById('preview-section');
    if (!section) return;

    section.innerHTML = '';

    // Unit mapping for each pollutant (WAQI returns AQI values)
    const pollutantUnits = {
        'PM2.5': 'AQI',
        'PM10': 'AQI',
        'AOD': 'unitless',
        'NO2': 'AQI',
        'SO2': 'AQI',
        'CO': 'AQI',
        'O3': 'AQI'
    };
    
    // Header
    const header = document.createElement('h2');
    header.innerText = 'Live Data Preview';
    header.style.fontSize = '1.75rem';
    header.style.marginBottom = '20px';
    header.style.color = 'var(--text-main)';
    section.appendChild(header);

    // Metadata Box
    const metadataBox = document.createElement('div');
    metadataBox.className = 'metadata-box';
    
    let timeStr = 'Unknown';
    if (metadata.generated_at) {
        const dateObj = new Date(metadata.generated_at + 'Z');
        timeStr = dateObj.toLocaleString();
    }

    metadataBox.innerHTML = `
        <div class="metadata-item">
            <span class="metadata-label">Location</span>
            <span class="metadata-value">${metadata.location || 'Unknown'}</span>
        </div>
        <div class="metadata-item">
            <span class="metadata-label">Data Source</span>
            <span class="metadata-value">${metadata.source || 'Unknown'}</span>
        </div>
        <div class="metadata-item">
            <span class="metadata-label">Last Updated</span>
            <span class="metadata-value">${timeStr}</span>
        </div>
    `;
    section.appendChild(metadataBox);

    // Pollutant Grid
    const grid = document.createElement('div');
    grid.className = 'preview-grid';

    const pollutants = ['PM2.5', 'PM10', 'AOD', 'NO2', 'CO', 'SO2', 'O3'];
    pollutants.forEach(pol => {
        if (!dataPreview[pol] || dataPreview[pol].length === 0) return;

        const unit = pollutantUnits[pol] || '';
        const card = document.createElement('div');
        card.className = 'preview-card';

        const title = document.createElement('h3');
        title.innerText = unit ? `${pol} (${unit})` : pol;
        card.appendChild(title);

        const table = document.createElement('table');
        table.className = 'preview-table';
        
        let tableHTML = `
            <thead>
                <tr>
                    <th>Date</th>
                    <th>Value</th>
                </tr>
            </thead>
            <tbody>
        `;

        // Limit cleanly to 10
        const rows = dataPreview[pol].slice(0, 10);
        rows.forEach(row => {
            let ts = row.timestamp || '--';
            let val = row.value;
            // Format values: show "No Data" for missing, toFixed(2) for numbers
            if (val === null || val === undefined) {
                val = '<span style="color: var(--text-muted, #94a3b8); font-style: italic;">No Data</span>';
            } else if (typeof val === 'number') {
                val = val.toFixed(2);
            }
            
            tableHTML += `<tr><td>${ts}</td><td>${val}</td></tr>`;
        });

        tableHTML += `</tbody>`;
        table.innerHTML = tableHTML;
        card.appendChild(table);
        grid.appendChild(card);
    });

    section.appendChild(grid);
    section.style.display = 'block';
}
