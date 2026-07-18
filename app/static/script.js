document.addEventListener('DOMContentLoaded', () => {
    const dropzone = document.getElementById('dropzone');
    const fileInput = document.getElementById('file-input');
    const browseBtn = document.getElementById('browse-btn');
    
    const previewSection = document.getElementById('preview-section');
    const imagePreview = document.getElementById('image-preview');
    const clearBtn = document.getElementById('clear-btn');
    const analyzeBtn = document.getElementById('analyze-btn');
    
    const loadingOverlay = document.getElementById('loading-overlay');
    const resultsSection = document.getElementById('results-section');
    const errorAlert = document.getElementById('error-alert');
    const errorMessage = document.getElementById('error-message');
    
    const predictionText = document.getElementById('prediction-text');
    const confidenceText = document.getElementById('confidence-text');
    const confidenceBar = document.getElementById('confidence-bar');
    const resetBtn = document.getElementById('reset-btn');
    
    let currentFile = null;

    // --- Drag and Drop Handlers ---
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        dropzone.addEventListener(eventName, preventDefaults, false);
    });

    function preventDefaults(e) {
        e.preventDefault();
        e.stopPropagation();
    }

    ['dragenter', 'dragover'].forEach(eventName => {
        dropzone.addEventListener(eventName, () => {
            dropzone.classList.add('dragover');
        }, false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropzone.addEventListener(eventName, () => {
            dropzone.classList.remove('dragover');
        }, false);
    });

    dropzone.addEventListener('drop', (e) => {
        const dt = e.dataTransfer;
        const files = dt.files;
        handleFiles(files);
    }, false);

    // --- Click Upload Handlers ---
    browseBtn.addEventListener('click', () => {
        fileInput.click();
    });
    
    dropzone.addEventListener('click', (e) => {
        if(e.target !== browseBtn) {
            fileInput.click();
        }
    });

    fileInput.addEventListener('change', function() {
        handleFiles(this.files);
    });

    // --- File Processing ---
    function handleFiles(files) {
        if (files.length === 0) return;
        
        const file = files[0];
        if (!file.type.startsWith('image/')) {
            showError('Please upload an image file (JPEG or PNG).');
            return;
        }

        currentFile = file;
        
        // Hide error if visible
        errorAlert.classList.add('hidden');
        resultsSection.classList.add('hidden');
        
        // Show preview
        const reader = new FileReader();
        reader.readAsDataURL(file);
        reader.onloadend = function() {
            imagePreview.src = reader.result;
            document.querySelector('.upload-section').classList.add('hidden');
            previewSection.classList.remove('hidden');
        }
    }

    // --- Clear Image ---
    clearBtn.addEventListener('click', () => {
        currentFile = null;
        fileInput.value = '';
        imagePreview.src = '#';
        previewSection.classList.add('hidden');
        resultsSection.classList.add('hidden');
        errorAlert.classList.add('hidden');
        document.querySelector('.upload-section').classList.remove('hidden');
    });
    
    resetBtn.addEventListener('click', () => {
        clearBtn.click();
    });

    // --- Analyze Image (Backend API Call) ---
    analyzeBtn.addEventListener('click', async () => {
        if (!currentFile) return;

        // UI states
        errorAlert.classList.add('hidden');
        resultsSection.classList.add('hidden');
        loadingOverlay.classList.remove('hidden');
        analyzeBtn.disabled = true;

        const formData = new FormData();
        formData.append('file', currentFile);

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                body: formData
            });

            const data = await response.json();

            if (!response.ok) {
                throw new Error(data.error || 'Server error occurred');
            }

            // Update UI with results
            predictionText.textContent = data.prediction;
            confidenceText.textContent = data.confidence;
            
            // Convert "98.50%" string to number for the width
            const confidenceNum = parseFloat(data.confidence);
            setTimeout(() => {
                confidenceBar.style.width = `${confidenceNum}%`;
            }, 100);

            // Show results
            loadingOverlay.classList.add('hidden');
            resultsSection.classList.remove('hidden');

        } catch (error) {
            console.error('Error:', error);
            showError(error.message);
            loadingOverlay.classList.add('hidden');
        } finally {
            analyzeBtn.disabled = false;
        }
    });

    function showError(msg) {
        errorMessage.textContent = msg;
        errorAlert.classList.remove('hidden');
    }
});
