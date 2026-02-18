// API Configuration
const API_URL = '/api/predict';

// Get DOM elements
const form = document.getElementById('predictionForm');
const yearInput = document.getElementById('yearInput');
const resultDiv = document.getElementById('result');
const errorDiv = document.getElementById('error');
const loadingDiv = document.getElementById('loading');
const tempValue = document.getElementById('tempValue');
const yearValue = document.getElementById('yearValue');
const errorMessage = document.getElementById('errorMessage');
const quickButtons = document.querySelectorAll('.quick-btn');

// Handle form submission
form.addEventListener('submit', async (e) => {
    e.preventDefault();
    
    const year = yearInput.value.trim();
    
    // Validate input
    if (!year) {
        showError('Please enter a year');
        return;
    }
    
    const yearNum = parseInt(year);
    if (isNaN(yearNum) || yearNum < 1800 || yearNum > 2200) {
        showError('Please enter a valid year between 1800 and 2200');
        return;
    }
    
    // Make prediction
    await predictTemperature(yearNum);
});

// Handle quick prediction buttons
quickButtons.forEach(button => {
    button.addEventListener('click', async () => {
        const year = parseInt(button.dataset.year);
        yearInput.value = year;
        await predictTemperature(year);
    });
});

// Function to call the API and get prediction
async function predictTemperature(year) {
    // Hide previous results and errors
    hideAll();
    showLoading();
    
    try {
        const response = await fetch(API_URL, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({ year: year })
        });
        
        const data = await response.json();
        
        if (!response.ok) {
            throw new Error(data.error || 'Prediction failed');
        }
        
        // Display result with animation
        displayResult(data);
        
    } catch (error) {
        console.error('Error:', error);
        showError(error.message || 'Failed to connect to the API. Please check if the server is running.');
    } finally {
        hideLoading();
    }
}

// Display the prediction result
function displayResult(data) {
    tempValue.textContent = data.temperature;
    yearValue.textContent = data.year;
    resultDiv.classList.remove('hidden');
    
    // Add animation effect
    resultDiv.style.animation = 'none';
    setTimeout(() => {
        resultDiv.style.animation = 'slideIn 0.4s ease-out';
    }, 10);
}

// Show error message
function showError(message) {
    errorMessage.textContent = message;
    errorDiv.classList.remove('hidden');
    
    // Add shake animation
    errorDiv.style.animation = 'shake 0.4s ease-out';
}

// Show loading spinner
function showLoading() {
    loadingDiv.classList.remove('hidden');
}

// Hide loading spinner
function hideLoading() {
    loadingDiv.classList.add('hidden');
}

// Hide all result elements
function hideAll() {
    resultDiv.classList.add('hidden');
    errorDiv.classList.add('hidden');
    loadingDiv.classList.add('hidden');
}

// Clear errors when typing
yearInput.addEventListener('input', () => {
    hideAll();
});

// Add enter key support for input
yearInput.addEventListener('keypress', (e) => {
    if (e.key === 'Enter') {
        form.dispatchEvent(new Event('submit'));
    }
});

// Load model info on page load
window.addEventListener('load', async () => {
    try {
        const response = await fetch('/api/health');
        const data = await response.json();
        console.log('Model Status:', data);
    } catch (error) {
        console.error('Could not check model status:', error);
    }
});