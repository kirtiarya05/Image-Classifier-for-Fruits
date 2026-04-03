/**
 * FruitVision AI - Logic Controller (Dynamic Classes + Persistence + Voice)
 * Powered by TensorFlow.js and MobileNet v2
 */

let mobilenet;
let model;
let webcam;
let isTraining = false;
let stopPrediction = false;

// Voice Engine
let voiceEnabled = true;
let lastAnnouncedClass = null;
let lastAnnounceTime = 0;

// Knowledge Engine
const wikiCache = new Map();
let currentKnowledgeClass = null;
let isFetchingKnowledge = false;

// Dynamic Data Store
const CLASS_NAMES = [];
const CLASS_COLORS = [];
const trainingData = []; 

// DOM Elements
const videoEl = document.getElementById('webcam');
const loaderEl = document.getElementById('loader');
const topPredEl = document.getElementById('top-prediction');
const confidenceBar = document.getElementById('confidence-bar');
const trainBtn = document.getElementById('train-btn');
const statusEl = document.getElementById('train-status');
const progressBar = document.getElementById('train-progress');
const statClass = document.getElementById('stat-class');
const statConf = document.getElementById('stat-conf');
const dynamicClassList = document.getElementById('dynamic-class-list');
const dynamicCharts = document.getElementById('dynamic-charts');
const newClassInput = document.getElementById('new-class-input');

/**
 * Initialize the application
 */
async function init() {
    console.log('Loading MobileNet...');
    try {
        mobilenet = await tf.loadLayersModel('https://storage.googleapis.com/tfjs-models/tfjs/mobilenet_v2_1.0_224/model.json');
        const layer = mobilenet.getLayer('out_relu'); 
        mobilenet = tf.model({inputs: mobilenet.inputs, outputs: layer.output});
        
        webcam = await tf.data.webcam(videoEl);
        loaderEl.style.display = 'none';
        
        checkExistingModel();
        predictLoop();
    } catch (err) {
        console.error('Initialization failed:', err);
        statusEl.innerText = "Error: Could not load model or camera.";
    }
}

/**
 * Check if a saved model exists in IndexedDB
 */
async function checkExistingModel() {
    try {
        const models = await tf.io.listModels();
        if (models['indexeddb://fruit-vision-model'] && localStorage.getItem('fruitVisionMetadata')) {
            document.getElementById('restore-model-btn').style.display = 'flex';
        }
    } catch(e) { console.warn("No existing model found."); }
}

/**
 * Add a new class dynamically from user input
 */
function handleAddClass(forceColor = null) {
    const rawName = newClassInput.value.trim();
    if (!rawName) return;
    
    // Capitalize first letter
    const className = rawName.charAt(0).toUpperCase() + rawName.slice(1);
    
    // Check for duplicates
    if (CLASS_NAMES.includes(className)) {
        alert("This fruit class already exists!");
        return;
    }

    const classId = CLASS_NAMES.length;
    CLASS_NAMES.push(className);
    trainingData.push([]);
    
    // Generate a vibrant color or use forced
    const hue = Math.floor(Math.random() * 360);
    const color = forceColor || `hsl(${hue}, 80%, 60%)`;
    if (!forceColor) CLASS_COLORS.push(color); // if forcing, it's manually loaded later

    // Inject Training Row UI
    const rowContent = `
        <div class="class-row" data-class="${classId}">
            <span class="class-label" style="color: ${color}">● ${className}</span>
            <div class="count-badge" id="count-${classId}">0</div>
            <button class="btn-icon btn-add" onclick="addExample(${classId})"><i class="bi bi-plus-circle"></i></button>
        </div>
    `;
    dynamicClassList.insertAdjacentHTML('beforeend', rowContent);

    // Inject Chart Bar UI
    const chartContent = `
        <div class="chart-bar-container">
            <div class="chart-label">${className}</div>
            <div class="chart-track"><div class="chart-fill" id="bar-${classId}" style="background-color: ${color}"></div></div>
        </div>
    `;
    dynamicCharts.insertAdjacentHTML('beforeend', chartContent);

    // Clear input
    newClassInput.value = '';
    checkDataReadiness();
}

/**
 * Capture an example for a specific class
 */
async function addExample(classId) {
    if (isTraining) return;

    const img = await webcam.capture();
    const embedding = mobilenet.predict(preprocess(img));
    
    trainingData[classId].push(embedding);
    
    const countEl = document.getElementById(`count-${classId}`);
    countEl.innerText = trainingData[classId].length;
    
    checkDataReadiness();
    
    const row = document.querySelector(`.class-row[data-class="${classId}"]`);
    row.style.background = 'rgba(255, 255, 255, 0.15)';
    setTimeout(() => row.style.background = '', 200);
}

/**
 * Check if we have enough data to train (needs >= 2 classes)
 */
function checkDataReadiness() {
    if (CLASS_NAMES.length < 2) {
        statusEl.innerText = "Please add at least 2 fruit classes.";
        trainBtn.disabled = true;
        return;
    }

    const allFilled = trainingData.every(arr => arr.length > 0);
    
    if (allFilled) {
        trainBtn.disabled = false;
        statusEl.innerText = "Data collected. Ready to train!";
    } else {
        statusEl.innerText = "Need at least 1 image per added fruit.";
        trainBtn.disabled = true;
    }
}

function preprocess(img) {
    return tf.tidy(() => {
        return img.resizeNearestNeighbor([224, 224])
                  .expandDims(0)
                  .toFloat()
                  .div(tf.scalar(127.5))
                  .sub(tf.scalar(1));
    });
}

/**
 * Build and train the custom classifier head
 */
async function trainModel() {
    isTraining = true;
    trainBtn.disabled = true;
    statusEl.innerText = "Training Custom Neural Network...";
    
    const NUM_CLASSES = CLASS_NAMES.length;

    const {xs, ys} = tf.tidy(() => {
        const embeddings = [];
        const labels = [];
        
        trainingData.forEach((examples, classId) => {
            examples.forEach(emb => {
                embeddings.push(emb);
                labels.push(classId);
            });
        });
        
        return {
            xs: tf.concat(embeddings, 0),
            ys: tf.oneHot(tf.tensor1d(labels, 'int32'), NUM_CLASSES)
        };
    });

    model = tf.sequential({
        layers: [
            tf.layers.flatten({inputShape: mobilenet.outputs[0].shape.slice(1)}),
            tf.layers.dense({units: 100, activation: 'relu', kernelRegularizer: tf.regularizers.l2({l2: 0.01})}),
            tf.layers.dense({units: NUM_CLASSES, activation: 'softmax'})
        ]
    });

    model.compile({
        optimizer: tf.train.adam(0.0001),
        loss: 'categoricalCrossentropy',
        metrics: ['accuracy']
    });

    const batchSize = Math.min(xs.shape[0], 16);
    await model.fit(xs, ys, {
        batchSize,
        epochs: 40,
        callbacks: {
            onEpochEnd: (epoch, logs) => {
                const progress = ((epoch + 1) / 40) * 100;
                progressBar.style.width = `${progress}%`;
                statusEl.innerText = `Training... Epoch ${epoch + 1} (Loss: ${logs.loss.toFixed(4)})`;
            }
        }
    });

    isTraining = false;
    statusEl.innerText = "Training Complete! Testing in Real-time...";
    progressBar.style.background = "#4ade80";
    document.getElementById('stat-status').innerText = "Dynamic Model Active";
    
    document.getElementById('save-model-btn').disabled = false;
}

/**
 * Main prediction loop
 */
async function predictLoop() {
    while (!stopPrediction) {
        if (model && !isTraining) {
            const img = await webcam.capture();
            
            tf.tidy(() => {
                const embedding = mobilenet.predict(preprocess(img));
                const prediction = model.predict(embedding);
                const scores = prediction.dataSync();
                
                updateUI(scores);
            });
            
            img.dispose();
        }
        await tf.nextFrame();
    }
}

/**
 * Update UI with prediction results
 */
function updateUI(scores) {
    const topClassIdx = tf.argMax(scores).dataSync()[0];
    const confidence = (scores[topClassIdx] * 100).toFixed(1);
    const topClassName = CLASS_NAMES[topClassIdx];
    
    // Top Prediction
    if (confidence > 75) {
        topPredEl.innerText = topClassName;
        topPredEl.style.color = CLASS_COLORS[topClassIdx];
        statClass.innerText = topClassName;
        statClass.style.color = CLASS_COLORS[topClassIdx];
        
        // Voice Announcement Logic
        if (confidence > 85) {
            announceFruit(topClassName);
        }
        
        // Insights Logic
        if (confidence > 80) {
            triggerKnowledgeFetch(topClassName);
        }
    } else {
        topPredEl.innerText = "Analyzing...";
        topPredEl.style.color = "inherit";
        statClass.innerText = "Uncertain";
        statClass.style.color = "inherit";
        lastAnnouncedClass = null; // Reset speech lock
    }
    
    confidenceBar.style.width = `${confidence}%`;
    statConf.innerText = `${confidence}%`;
    
    // Update individual bars dynamically
    scores.forEach((score, i) => {
        const bar = document.getElementById(`bar-${i}`);
        if(bar) bar.style.width = `${score * 100}%`;
    });
}

/**
 * Announce the fruit name via Web Speech API
 */
function announceFruit(className) {
    if (!voiceEnabled || !window.speechSynthesis) return;
    
    const now = Date.now();
    // Speak only if it's a new fruit, or 5 seconds have passed since last announcement
    if (className !== lastAnnouncedClass || (now - lastAnnounceTime > 5000)) {
        window.speechSynthesis.cancel();
        const utterance = new SpeechSynthesisUtterance(`I see a ${className}`);
        utterance.rate = 1.0;
        utterance.pitch = 1.1;
        window.speechSynthesis.speak(utterance);
        
        lastAnnouncedClass = className;
        lastAnnounceTime = now;
    }
}

/**
 * Persistence: Save Model to Browser IndexedDB
 */
async function saveModelToBrowser() {
    if (!model) return;
    try {
        await model.save('indexeddb://fruit-vision-model');
        const metadata = { names: CLASS_NAMES, colors: CLASS_COLORS };
        localStorage.setItem('fruitVisionMetadata', JSON.stringify(metadata));
        
        const saveBtn = document.getElementById('save-model-btn');
        saveBtn.innerHTML = '<i class="bi bi-check-circle-fill"></i> Saved!';
        setTimeout(() => {
            saveBtn.innerHTML = '<i class="bi bi-cloud-arrow-up"></i> Save AI';
            document.getElementById('restore-model-btn').style.display = 'flex';
        }, 2000);
    } catch (e) {
        alert("Failed to save model: " + e.message);
    }
}

/**
 * Persistence: Restore Model from Browser IndexedDB
 */
async function restoreModelFromBrowser() {
    try {
        const metadataRaw = localStorage.getItem('fruitVisionMetadata');
        if (!metadataRaw) return;
        
        const metadata = JSON.parse(metadataRaw);
        
        // Rebuild UI
        metadata.names.forEach((name, i) => {
            newClassInput.value = name;
            handleAddClass(metadata.colors[i]);
        });
        
        // Inject correct colors
        CLASS_COLORS.length = 0;
        metadata.colors.forEach(c => CLASS_COLORS.push(c));
        
        // Load model
        model = await tf.loadLayersModel('indexeddb://fruit-vision-model');
        
        statusEl.innerText = "Restored previous model. Active!";
        document.getElementById('stat-status').innerText = "Dynamic Model Active (Restored)";
        trainBtn.disabled = true; // Disable train since we already loaded one
        
        document.getElementById('restore-model-btn').style.display = 'none';
        document.getElementById('save-model-btn').disabled = false;
        progressBar.style.width = `100%`;
        progressBar.style.background = "#4ade80";

    } catch (e) {
        alert("Failed to restore model. You may need to retrain. Error: " + e.message);
    }
}

/**
 * UI: Toggle Voice Audio
 */
function toggleVoice() {
    voiceEnabled = !voiceEnabled;
    const btn = document.getElementById('voice-toggle');
    if (voiceEnabled) {
        btn.classList.add('active-mode');
        btn.innerHTML = '<i class="bi bi-volume-up-fill"></i> Voice: ON';
    } else {
        btn.classList.remove('active-mode');
        btn.innerHTML = '<i class="bi bi-volume-mute-fill"></i> Voice: OFF';
        window.speechSynthesis.cancel();
    }
}

// Interaction Handlers
document.getElementById('cam-toggle').onclick = () => {
    stopPrediction = !stopPrediction;
    const icon = document.getElementById('cam-toggle').querySelector('i');
    if (stopPrediction) {
        icon.className = 'bi bi-camera-video-fill';
        document.getElementById('cam-toggle').innerHTML = '<i class="bi bi-camera-video"></i> Resume Feed';
    } else {
        icon.className = 'bi bi-camera-video-off';
        document.getElementById('cam-toggle').innerHTML = '<i class="bi bi-camera-video-off"></i> Pause Feed';
        predictLoop();
    }
};

newClassInput.addEventListener('keypress', function (e) {
    if (e.key === 'Enter') {
        handleAddClass();
    }
});

document.getElementById('file-upload').onchange = async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    
    const reader = new FileReader();
    reader.onload = async (event) => {
        const img = new Image();
        img.src = event.target.result;
        img.onload = async () => {
            if (model) {
                const tensor = tf.browser.fromPixels(img);
                tf.tidy(() => {
                    const embedding = mobilenet.predict(preprocess(tensor));
                    const prediction = model.predict(embedding);
                    const scores = prediction.dataSync();
                    updateUI(scores);
                    statusEl.innerText = "Image Classified.";
                });
                tensor.dispose();
            } else {
                alert("Please build or restore a model first.");
            }
        };
    };
    reader.readAsDataURL(file);
};

// Start
init();

/**
 * Knowledge Engine logic (Wikipedia API)
 */
function triggerKnowledgeFetch(className) {
    if (className === currentKnowledgeClass || isFetchingKnowledge) return;
    
    currentKnowledgeClass = className;
    fetchKnowledge(className);
}

async function fetchKnowledge(className) {
    isFetchingKnowledge = true;
    const titleEl = document.getElementById('insight-title');
    const contentEl = document.getElementById('insight-content');
    const imageBox = document.getElementById('insight-image-box');
    
    // Show Loading Skeleton
    titleEl.innerHTML = '<div class="skeleton skeleton-title"></div>';
    contentEl.innerHTML = `
        <div class="skeleton skeleton-text"></div>
        <div class="skeleton skeleton-text"></div>
        <div class="skeleton skeleton-text" style="width: 70%"></div>
    `;
    imageBox.innerHTML = '<div class="skeleton skeleton-box"></div>';
    
    if (wikiCache.has(className)) {
        renderKnowledge(className, wikiCache.get(className));
        isFetchingKnowledge = false;
        return;
    }
    
    try {
        const response = await fetch(`https://en.wikipedia.org/api/rest_v1/page/summary/${className}`);
        if (!response.ok) throw new Error("Not found");
        const data = await response.json();
        
        const payload = {
            title: data.title || className,
            extract: data.extract || "No detailed summary available for this item.",
            imageUrl: data.thumbnail ? data.thumbnail.source : null,
            url: data.content_urls ? data.content_urls.desktop.page : '#'
        };
        
        wikiCache.set(className, payload);
        renderKnowledge(className, payload);
        
    } catch (e) {
        wikiCache.set(className, null);
        renderKnowledge(className, null);
    }
    isFetchingKnowledge = false;
}

function renderKnowledge(className, payload) {
    const titleEl = document.getElementById('insight-title');
    const contentEl = document.getElementById('insight-content');
    const imageBox = document.getElementById('insight-image-box');
    
    if (!payload) {
        titleEl.innerText = className;
        contentEl.innerHTML = `<p class="text-gray">No encyclopedia entry found for "${className}". It might be too specific or require a generic name.</p>`;
        imageBox.innerHTML = '<i class="bi bi-question-circle text-gray insight-placeholder-icon"></i>';
        return;
    }
    
    titleEl.innerText = payload.title;
    contentEl.innerHTML = `<p>${payload.extract} <a href="${payload.url}" target="_blank">Read more</a></p>`;
    
    if (payload.imageUrl) {
        imageBox.innerHTML = `<img src="${payload.imageUrl}" alt="${payload.title}">`;
    } else {
        imageBox.innerHTML = '<i class="bi bi-journal-check text-primary insight-placeholder-icon"></i>';
    }
}
