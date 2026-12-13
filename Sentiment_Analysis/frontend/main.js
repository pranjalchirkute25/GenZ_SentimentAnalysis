const API_BASE_URL = 'http://localhost:5000';

/**
 * Check if the backend API is online and the models are loaded.
 */
async function checkApiStatus() {
    const statusDot = document.querySelector('.status-dot');
    const statusText = document.querySelector('.status-text');
    const statusContainer = document.getElementById('api-status');

    try {
        const response = await fetch(`${API_BASE_URL}/status`);
        const data = await response.json();

        if (data.status === 'online' && data.models_loaded) {
            statusContainer.className = 'status-indicator online';
            statusText.textContent = 'API Online';
        } else if (data.status === 'online' && !data.models_loaded) {
            statusContainer.className = 'status-indicator offline';
            statusText.textContent = 'Models Missing';
        } else {
            throw new Error('Invalid response');
        }
    } catch (error) {
        statusContainer.className = 'status-indicator offline';
        statusText.textContent = 'API Offline';
    }
}

document.addEventListener('DOMContentLoaded', () => {
    
    // Initial status check
    checkApiStatus();
    // Poll API status every 10 seconds
    setInterval(checkApiStatus, 10000);

    // Initialize Particle Background
    initParticles();
    
    // Single Analyze
    const analyzeBtn = document.getElementById('analyzeBtn');
    const feedbackInput = document.getElementById('feedbackInput');
    const resultContainer = document.getElementById('resultContainer');
    const resSentiment = document.getElementById('res-sentiment');
    const resMeaning = document.getElementById('res-meaning');
    const resKeywords = document.getElementById('res-keywords');

    analyzeBtn.addEventListener('click', async () => {
        const text = feedbackInput.value.trim();
        if (!text) return;

        // Loading state
        analyzeBtn.textContent = 'Analyzing...';
        analyzeBtn.disabled = true;

        try {
            const res = await fetch(`${API_BASE_URL}/analyze`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ text })
            });

            if (!res.ok) throw new Error(`Server responded with ${res.status}`);
            
            const data = await res.json();

            // Populate
            resSentiment.textContent = data.sentiment;
            
            // Format keywords
            if (data.keywords && data.keywords.length > 0) {
                resKeywords.innerHTML = data.keywords.map(kw => `<span class="badge">${kw}</span>`).join('');
            } else {
                resKeywords.textContent = "None";
            }

            // Generate elaborated response
            const kwList = data.keywords && data.keywords.length > 0 ? data.keywords.join(', ') : 'no specific keywords';
            let elaboration = `Based on our AI analysis, the sentiment is classified as <strong>${data.sentiment}</strong>. `;
            elaboration += `The core intent translates to: <strong>"${data.meaning}"</strong>. `;
            
            if (data.sentiment.toLowerCase() === 'positive') {
                elaboration += `This indicates a favorable user experience, specifically highlighting ${kwList}.`;
            } else if (data.sentiment.toLowerCase() === 'negative') {
                elaboration += `This suggests the user is facing issues or expressing dissatisfaction related to ${kwList}.`;
            } else {
                elaboration += `The feedback is neutral, touching upon ${kwList}.`;
            }
            
            resMeaning.innerHTML = elaboration;

            // Colors for sentiment
            const sentimentBox = document.querySelector('.sentiment-box');
            sentimentBox.className = `result-box sentiment-box ${data.sentiment.toLowerCase()}`;

            resultContainer.classList.remove('hidden');
        } catch (error) {
            console.error('Error:', error);
            alert("Failed to connect to backend. Is it running?");
        } finally {
            analyzeBtn.textContent = 'Analyze Feedback 🚀';
            analyzeBtn.disabled = false;
        }
    });

    // Bulk Analyze
    const bulkAnalyzeBtn = document.getElementById('bulkAnalyzeBtn');
    const bulkInput = document.getElementById('bulkInput');
    const bulkResultContainer = document.getElementById('bulkResultContainer');
    const bulkTableBody = document.getElementById('bulkTableBody');

    bulkAnalyzeBtn.addEventListener('click', async () => {
        const lines = bulkInput.value.split('\n').map(l => l.trim()).filter(l => l);
        if (lines.length === 0) return;

        bulkAnalyzeBtn.textContent = 'Running Batch...';
        bulkAnalyzeBtn.disabled = true;

        try {
            const res = await fetch(`${API_BASE_URL}/analyze/bulk`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ texts: lines })
            });

            if (!res.ok) throw new Error(`Server responded with ${res.status}`);

            const data = await res.json();

            bulkTableBody.innerHTML = '';
            
            data.forEach(item => {
                const tr = document.createElement('tr');

                let kwHtml = item.keywords.map(kw => `<span class="badge badge-sm">${kw}</span>`).join('');
                if (!kwHtml) kwHtml = '-';

                tr.innerHTML = `
                    <td>${item.text}</td>
                    <td><span class="status ${item.sentiment.toLowerCase()}">${item.sentiment}</span></td>
                    <td>Based on the AI, the sentiment is ${item.sentiment}. The core intent translates to: "${item.meaning}".</td>
                    <td>${kwHtml}</td>
                `;
                bulkTableBody.appendChild(tr);
            });

            bulkResultContainer.classList.remove('hidden');
        } catch (error) {
            console.error('Error:', error);
            alert("Failed to connect to backend for bulk analysis.");
        } finally {
            bulkAnalyzeBtn.textContent = 'Run Batch Analysis ⚡';
            bulkAnalyzeBtn.disabled = false;
        }
    });

});

/**
 * Lightweight Particle Engine
 */
function initParticles() {
    const canvas = document.getElementById('particles-js');
    const ctx = canvas.getContext('2d');
    let particles = [];
    let animationId;

    function resize() {
        canvas.width = window.innerWidth;
        canvas.height = window.innerHeight;
    }

    class Particle {
        constructor() {
            this.x = Math.random() * canvas.width;
            this.y = Math.random() * canvas.height;
            this.size = Math.random() * 1.5 + 0.5;
            this.speedX = Math.random() * 0.5 - 0.25;
            this.speedY = Math.random() * 0.5 - 0.25;
            this.opacity = Math.random() * 0.5 + 0.1;
        }

        update() {
            this.x += this.speedX;
            this.y += this.speedY;

            if (this.x > canvas.width) this.x = 0;
            if (this.x < 0) this.x = canvas.width;
            if (this.y > canvas.height) this.y = 0;
            if (this.y < 0) this.y = canvas.height;
        }

        draw() {
            ctx.fillStyle = `rgba(255, 255, 255, ${this.opacity})`;
            ctx.beginPath();
            ctx.arc(this.x, this.y, this.size, 0, Math.PI * 2);
            ctx.fill();
        }
    }

    function createParticles() {
        const count = Math.floor((canvas.width * canvas.height) / 8000); // Density relative to screen size
        particles = [];
        for (let i = 0; i < count; i++) {
            particles.push(new Particle());
        }
    }

    function animate() {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        particles.forEach(p => {
            p.update();
            p.draw();
        });
        animationId = requestAnimationFrame(animate);
    }

    window.addEventListener('resize', () => {
        resize();
        createParticles();
    });

    resize();
    createParticles();
    animate();
}
