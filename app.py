from flask import Flask, render_template_string, request, jsonify, send_file
from werkzeug.utils import secure_filename
import os
import json
from datetime import datetime
import threading
from fast_analyzer import analyze_video
import random
import time
from threading import Lock
import shutil
from striker_pro import StrikerPro, get_welcome_message  # ✅ NEW!
from dotenv import load_dotenv

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['OUTPUT_FOLDER'] = 'outputs/web_results'
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB

# Ensure folders exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)

# Load environment variables
load_dotenv()
GROQ_API_KEY = os.getenv('GROQ_API_KEY')

# ✅ NEW: Store chatbot instances per task
chatbots = {}  # Format: {task_id: StrikerPro instance}

# ✅ FIX: Thread-safe task storage
tasks = {}
tasks_lock = Lock()

# ✅ FIX: Allowed video formats
ALLOWED_EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.webm'}

# Read HTML template
with open('templates/index.html', 'r', encoding='utf-8') as f:
    HTML_TEMPLATE = f.read()


def cleanup_old_tasks():
    """✅ FIX: Remove tasks older than 1 hour"""
    current_time = time.time()
    with tasks_lock:
        to_remove = []
        for task_id, task_data in tasks.items():
            if 'timestamp' in task_data:
                age = current_time - task_data['timestamp']
                if age > 3600:  # 1 hour
                    to_remove.append(task_id)
        
        for task_id in to_remove:
            # Delete output folder
            if 'output_folder' in tasks[task_id]:
                try:
                    shutil.rmtree(tasks[task_id]['output_folder'])
                    print(f"🗑️ Cleaned up task: {task_id}")
                except Exception as e:
                    print(f"⚠ Cleanup warning: {e}")
            
            # Delete chatbot instance
            if task_id in chatbots:
                del chatbots[task_id]
            
            del tasks[task_id]
        
        if to_remove:
            print(f"🧹 Cleaned up {len(to_remove)} old tasks")


# Cleanup on exit
import atexit
atexit.register(cleanup_old_tasks)


@app.route('/')
def index():
    """Main page"""
    return render_template_string(HTML_TEMPLATE)


@app.route('/upload', methods=['POST'])
def upload():
    """✅ FIXED: Handle video upload with proper validation"""
    try:
        if 'video' not in request.files:
            return jsonify({'error': 'No video file provided'}), 400
        
        video = request.files['video']
        if video.filename == '':
            return jsonify({'error': 'No video selected'}), 400
        
        # ✅ FIX: Validate file extension
        file_ext = os.path.splitext(video.filename)[1].lower()
        if file_ext not in ALLOWED_EXTENSIONS:
            return jsonify({
                'error': f'Invalid file type. Allowed: {", ".join(ALLOWED_EXTENSIONS)}'
            }), 400
        
        # ✅ FIX: Validate file size
        video.seek(0, os.SEEK_END)
        file_size = video.tell()
        video.seek(0)
        
        if file_size > 500 * 1024 * 1024:
            return jsonify({'error': 'File too large. Maximum 500MB'}), 400
        
        if file_size < 1024:  # Less than 1KB
            return jsonify({'error': 'File too small. Might be corrupted'}), 400
        
        # Get options
        options = {
            'speed': request.form.get('speed') == 'true',
            'team_classification': request.form.get('team') == 'true',
            'distance': request.form.get('distance') == 'true',
            'heatmap': request.form.get('heatmap') == 'true'
        }
        
        print(f"\n📊 Received options: {options}")
        
        if not any(options.values()):
            return jsonify({'error': 'Please select at least one analysis option'}), 400
        
        # Save video
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = secure_filename(video.filename)
        unique_name = f"{timestamp}_{filename}"
        video_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_name)
        
        print(f"💾 Saving video: {video_path}")
        video.save(video_path)
        
        # Verify saved file
        if not os.path.exists(video_path):
            return jsonify({'error': 'Failed to save video file'}), 500
        
        # Create output folder
        output_folder = os.path.join(app.config['OUTPUT_FOLDER'], timestamp)
        os.makedirs(output_folder, exist_ok=True)
        
        # ✅ FIX: Thread-safe task initialization
        task_id = timestamp
        with tasks_lock:
            tasks[task_id] = {
                'status': 'processing',
                'progress': 0,
                'filename': filename,
                'timestamp': time.time()
            }
        
        print(f"🚀 Starting analysis for task: {task_id}\n")
        
        # Start processing in background
        thread = threading.Thread(
            target=process_video,
            args=(task_id, video_path, output_folder, options),
            daemon=True
        )
        thread.start()
        
        return jsonify({
            'task_id': task_id,
            'message': 'Analysis started successfully'
        })
        
    except Exception as e:
        print(f"❌ Upload error: {e}")
        return jsonify({'error': str(e)}), 500


def process_video(task_id, video_path, output_folder, options):
    """Process video in background"""
    try:
        print(f"\n{'='*70}")
        print(f"🎬 Processing Task: {task_id}")
        print(f"{'='*70}\n")
        
        # Run analysis
        results = analyze_video(video_path, output_folder, options)
        
        # ✅ FIX: Thread-safe task update
        with tasks_lock:
            tasks[task_id] = {
                'status': 'complete',
                'progress': 100,
                'results': results,
                'output_folder': output_folder,
                'options': options,
                'timestamp': time.time()
            }
        
        print(f"\n✅ Task {task_id} completed!\n")
        
        # Cleanup uploaded video
        try:
            os.remove(video_path)
            print(f"🗑️ Cleaned up temporary video\n")
        except Exception as e:
            print(f"⚠ Cleanup warning: {e}")
        
    except Exception as e:
        print(f"\n❌ Error processing task {task_id}: {e}\n")
        with tasks_lock:
            tasks[task_id] = {
                'status': 'error',
                'error': str(e),
                'timestamp': time.time()
            }


@app.route('/status/<task_id>')
def status(task_id):
    """Check analysis status"""
    with tasks_lock:
        if task_id not in tasks:
            return jsonify({'error': 'Task not found'}), 404
        return jsonify(tasks[task_id])


@app.route('/download/<task_id>/<file_type>')
def download(task_id, file_type):
    """Download result files"""
    with tasks_lock:
        if task_id not in tasks:
            return jsonify({'error': 'Task not found'}), 404
        
        task = tasks[task_id]
    
    if task['status'] != 'complete':
        return jsonify({'error': 'Analysis not complete yet'}), 400
    
    files = {
        'video': 'analyzed_video.mp4',
        'heatmap': 'heatmap.png',
        'report': 'analysis_report.txt'
    }
    
    if file_type not in files:
        return jsonify({'error': 'Invalid file type'}), 400
    
    file_path = os.path.join(task['output_folder'], files[file_type])
    
    if not os.path.exists(file_path):
        return jsonify({'error': f'{file_type} not found'}), 404
    
    return send_file(file_path, as_attachment=True)


@app.route('/chat', methods=['POST'])
def chat():
    """✅ NEW: STRIKER PRO AI Chatbot - Intelligent Football Assistant"""
    try:
        data = request.json
        user_msg = data.get('message', '').strip()
        task_id = data.get('task_id')
        
        if not user_msg:
            return jsonify({'response': 'Please ask me something! 😊'})
        
        # Check if task exists and is complete
        with tasks_lock:
            if not task_id or task_id not in tasks:
                return jsonify({
                    'response': """Hey! 👋 I'd love to help, but I don't see any video analysis yet!

Upload a match video first, let me analyze it, and THEN we can have an amazing conversation about your game! 🎯⚽

What are you waiting for? Let's analyze some football! 🔥"""
                })
            
            task = tasks[task_id]
            
            if task['status'] != 'complete':
                return jsonify({
                    'response': """Hold on! ⏳ Your video is still being analyzed!

I'm working hard on:
- 🤖 Detecting all players
- 🎨 Identifying team colors
- ⚡ Calculating speeds
- 📏 Measuring distances
- 🔥 Generating heatmap

Give me a moment and we'll dive deep into your match! Almost there! 💪"""
                })
        
        # Get or create chatbot for this task
        if task_id not in chatbots:
            try:
                # Create new STRIKER PRO instance
                chatbots[task_id] = StrikerPro(api_key=GROQ_API_KEY)
                
                # Set video context
                chatbots[task_id].set_video_context(task['results'])
                
                # If this is first message, send welcome
                if user_msg.lower() in ['hi', 'hello', 'hey', 'start', 'begin']:
                    return jsonify({'response': get_welcome_message()})
            
            except Exception as e:
                return jsonify({
                    'response': f"""Oops! Couldn't initialize STRIKER PRO! 😅

Error: {str(e)}

💡 Possible issues:
- Check your Groq API key in app.py
- Make sure you have internet connection
- Verify Groq service is working

Try refreshing the page! 🔄"""
                })
        
        # Get chatbot instance
        striker = chatbots[task_id]
        
        # Generate response using AI
        response = striker.chat(user_msg)
        
        return jsonify({'response': response})
        
    except Exception as e:
        print(f"❌ Chat error: {e}")
        return jsonify({
            'response': f"""Oops! Something went wrong! 😅

Error: {str(e)}

💡 Quick fixes:
- Check your internet connection
- Make sure Groq API is working
- Try refreshing the page
- Verify your API key is correct

Ask me again! 🎯"""
        })


if __name__ == '__main__':
    print("\n" + "="*70)
    print("⚽ FOOTBALL MATCH ANALYZER - WEB INTERFACE")
    print("="*70)
    print("\n🚀 Server at: http://localhost:5000")
    print("📝 Upload video and select options")
    print("⏱️  Processing: ~30-60 seconds")
    print("\n💡 Features:")
    print("   • Speed tracking with trajectories")
    print("   • Team classification (Any jersey colors!)")
    print("   • Distance measurements")
    print("   • Movement heatmaps")
    print("   • STRIKER PRO AI chatbot 🤖")
    print("\n⌨️  Press Ctrl+C to stop")
    print("="*70 + "\n")
    
    app.run(debug=True, port=5000, threaded=True)