let currentTaskId = null;
let conversationHistory = [];

// Handle video file selection
document.getElementById('videoInput').addEventListener('change', function(e) {
    const file = e.target.files[0];
    if (file) {
        document.getElementById('fileName').textContent = `Selected: ${file.name}`;
        document.getElementById('optionsSection').style.display = 'block';
    }
});

// Start analysis
async function startAnalysis() {
    const videoInput = document.getElementById('videoInput');
    const file = videoInput.files[0];
    
    if (!file) {
        alert('Please select a video file first!');
        return;
    }
    
    // Get options
    const formData = new FormData();
    formData.append('video', file);
    formData.append('speed', document.getElementById('speedOption').checked);
    formData.append('team_classification', document.getElementById('teamOption').checked);
    formData.append('distance', document.getElementById('distanceOption').checked);
    formData.append('heatmap', document.getElementById('heatmapOption').checked);
    
    // Hide upload, show progress
    document.getElementById('uploadSection').style.display = 'none';
    document.getElementById('progressSection').style.display = 'block';
    
    try {
        // Upload video
        const response = await fetch('/upload', {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        
        if (response.ok) {
            currentTaskId = data.task_id;
            checkStatus();
        } else {
            alert('Error: ' + data.error);
            resetApp();
        }
    } catch (error) {
        alert('Upload failed: ' + error.message);
        resetApp();
    }
}

// Check analysis status
async function checkStatus() {
    if (!currentTaskId) return;
    
    try {
        const response = await fetch(`/status/${currentTaskId}`);
        const data = await response.json();
        
        if (data.status === 'processing') {
            // Update progress (simulated)
            const progress = Math.min(data.progress || 50, 90);
            document.getElementById('progressFill').style.width = progress + '%';
            document.getElementById('statusText').textContent = 'Analyzing video...';
            
            // Check again after 2 seconds
            setTimeout(checkStatus, 2000);
        } else if (data.status === 'complete') {
            document.getElementById('progressFill').style.width = '100%';
            document.getElementById('statusText').textContent = 'Complete!';
            
            setTimeout(() => {
                displayResults(data.results);
            }, 500);
        } else if (data.status === 'error') {
            alert('Analysis error: ' + data.error);
            resetApp();
        }
    } catch (error) {
        console.error('Status check failed:', error);
        setTimeout(checkStatus, 2000);
    }
}

// Display results
function displayResults(results) {
    document.getElementById('progressSection').style.display = 'none';
    document.getElementById('resultsSection').style.display = 'block';
    
    // Video info
    document.getElementById('videoInfo').innerHTML = `
        <p><strong>Resolution:</strong> ${results.video_info.resolution}</p>
        <p><strong>FPS:</strong> ${results.video_info.fps}</p>
        <p><strong>Duration:</strong> ${results.video_info.duration.toFixed(1)}s</p>
        <p><strong>Processing Time:</strong> ${results.analysis_time}</p>
    `;
    
    // Player info
    document.getElementById('playerInfo').innerHTML = `
        <p><strong>Total Detected:</strong> ${results.players.total_detected}</p>
        <p><strong>Avg per Frame:</strong> ${results.players.avg_per_frame.toFixed(1)}</p>
    `;
    
    // Team info
    if (results.teams) {
        document.getElementById('teamCard').style.display = 'block';
        document.getElementById('teamInfo').innerHTML = `
            <p><strong>Team A:</strong> ${results.teams.team_a.total_detections} (${results.teams.team_a.percentage.toFixed(1)}%)</p>
            <p><strong>Team B:</strong> ${results.teams.team_b.total_detections} (${results.teams.team_b.percentage.toFixed(1)}%)</p>
        `;
    }
    
    // Speed info
    if (results.speed) {
        document.getElementById('speedCard').style.display = 'block';
        document.getElementById('speedInfo').innerHTML = `
            <p><strong>Max Speed:</strong> ${results.speed.max_speed.toFixed(1)} km/h</p>
            <p><strong>Avg Speed:</strong> ${results.speed.avg_speed.toFixed(1)} km/h</p>
        `;
    }
    
    // Show heatmap download if available
    if (results.video_info.heatmap) {
        document.getElementById('heatmapDownload').style.display = 'inline-block';
    }
    
    // Show chat button
    document.getElementById('chatToggle').style.display = 'block';
}

// Download file
function downloadFile(type) {
    if (!currentTaskId) return;
    window.location.href = `/download/${currentTaskId}/${type}`;
}

// Reset app
function resetApp() {
    location.reload();
}

// Chatbot functions
function toggleChat() {
    const chatSection = document.getElementById('chatbotSection');
    const chatToggle = document.getElementById('chatToggle');
    
    if (chatSection.style.display === 'none' || !chatSection.style.display) {
        chatSection.style.display = 'flex';
        chatToggle.style.display = 'none';
        
        // Welcome message if first time
        if (conversationHistory.length === 0) {
            addBotMessage("Hi! I'm your football analytics assistant. Ask me anything about the analysis results!");
        }
    } else {
        chatSection.style.display = 'none';
        chatToggle.style.display = 'block';
    }
}

function handleChatKeypress(event) {
    if (event.key === 'Enter') {
        sendMessage();
    }
}

async function sendMessage() {
    const input = document.getElementById('chatInput');
    const message = input.value.trim();
    
    if (!message) return;
    
    // Add user message to chat
    addUserMessage(message);
    input.value = '';
    
    // Add user message to history
    conversationHistory.push({
        role: 'user',
        content: message
    });
    
    // Show typing indicator
    const typingId = addBotMessage('Thinking...');
    
    try {
        const response = await fetch('/chat', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                message: message,
                task_id: currentTaskId,
                history: conversationHistory
            })
        });
        
        const data = await response.json();
        
        // Remove typing indicator
        document.getElementById(typingId).remove();
        
        if (response.ok) {
            // Add bot response
            addBotMessage(data.response);
            
            // Update conversation history
            conversationHistory = data.conversation || conversationHistory;
            conversationHistory.push({
                role: 'assistant',
                content: data.response
            });
        } else {
            addBotMessage('Sorry, I encountered an error. Please try again.');
        }
    } catch (error) {
        document.getElementById(typingId).remove();
        addBotMessage('Sorry, I couldn\'t connect. Please check your internet connection.');
    }
}

function addUserMessage(text) {
    const messagesDiv = document.getElementById('chatMessages');
    const messageDiv = document.createElement('div');
    messageDiv.className = 'message user-message';
    messageDiv.textContent = text;
    messagesDiv.appendChild(messageDiv);
    messagesDiv.scrollTop = messagesDiv.scrollHeight;
}

function addBotMessage(text) {
    const messagesDiv = document.getElementById('chatMessages');
    const messageDiv = document.createElement('div');
    messageDiv.className = 'message bot-message';
    messageDiv.id = 'msg-' + Date.now();
    messageDiv.textContent = text;
    messagesDiv.appendChild(messageDiv);
    messagesDiv.scrollTop = messagesDiv.scrollHeight;
    return messageDiv.id;
}
// Chatbot Variables
let currentTaskId = null;

// Toggle chatbot
function toggleChat() {
    const chatSection = document.getElementById('chatbotSection');
    const chatToggle = document.getElementById('chatToggle');
    
    if (chatSection.style.display === 'none' || !chatSection.style.display) {
        chatSection.style.display = 'flex';
        chatToggle.style.display = 'none';
    } else {
        chatSection.style.display = 'none';
        chatToggle.style.display = 'block';
    }
}

// Handle Enter key
function handleChatKeypress(event) {
    if (event.key === 'Enter') {
        sendMessage();
    }
}

// Send message to chatbot
async function sendMessage() {
    const input = document.getElementById('chatInput');
    const message = input.value.trim();
    
    if (!message) return;
    
    // Add user message
    addMessage(message, 'user');
    input.value = '';
    
    // Show typing indicator
    const typingId = addMessage('Thinking...', 'bot');
    
    try {
        const response = await fetch('/chat', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                message: message,
                task_id: currentTaskId
            })
        });
        
        const data = await response.json();
        
        // Remove typing indicator
        document.getElementById(typingId).remove();
        
        if (response.ok) {
            addMessage(data.response, 'bot');
        } else {
            addMessage('Sorry, I encountered an error.', 'bot');
        }
        
    } catch (error) {
        document.getElementById(typingId).remove();
        addMessage('Sorry, connection failed.', 'bot');
    }
}

// Add message to chat
function addMessage(text, type) {
    const messagesDiv = document.getElementById('chatMessages');
    const messageDiv = document.createElement('div');
    const messageId = 'msg-' + Date.now();
    
    messageDiv.id = messageId;
    messageDiv.className = `message ${type}-message`;
    messageDiv.textContent = text;
    
    messagesDiv.appendChild(messageDiv);
    messagesDiv.scrollTop = messagesDiv.scrollHeight;
    
    return messageId;
}

// Update this function to store task_id
async function startAnalysis() {
    // ... existing code ...
    
    // After successful upload, store task_id
    if (response.ok) {
        currentTaskId = data.task_id;  // Add this line
        checkStatus();
    }
}