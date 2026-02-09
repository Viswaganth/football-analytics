# 📦 Installation Guide - MatchVision AI

Complete step-by-step installation instructions.

---

## 🖥️ System Requirements

### Minimum Requirements:
- **OS**: Windows 10/11, macOS 10.14+, or Linux (Ubuntu 18.04+)
- **Python**: 3.8 or higher
- **RAM**: 4GB minimum (8GB recommended)
- **Storage**: 2GB free space
- **Internet**: Required for first-time model download

### Recommended:
- **GPU**: NVIDIA GPU with CUDA support (optional, for faster processing)
- **RAM**: 8GB or more
- **Storage**: 5GB free space

---

## 📥 Step-by-Step Installation

### Step 1: Install Python

**Check if Python is installed:**
```bash
python --version
```

**If not installed:**
- **Windows**: Download from [python.org](https://www.python.org/downloads/)
- **macOS**: `brew install python3`
- **Linux**: `sudo apt-get install python3 python3-pip`

---

### Step 2: Download Project

**Option A: Clone with Git**
```bash
git clone https://github.com/yourusername/matchvision-ai.git
cd matchvision-ai
```

**Option B: Download ZIP**
1. Download the project ZIP file
2. Extract to a folder
3. Open terminal in that folder

---

### Step 3: Create Virtual Environment (Recommended)

**Why?** Keeps dependencies isolated from other Python projects.

**Create virtual environment:**
```bash
python -m venv venv
```

**Activate it:**

**Windows:**
```bash
venv\Scripts\activate
```

**macOS/Linux:**
```bash
source venv/bin/activate
```

**You should see `(venv)` in your terminal.**

---

### Step 4: Install Dependencies

**Install all required packages:**
```bash
pip install -r requirements.txt
```

**This will install:**
- Flask (web framework)
- OpenCV (video processing)
- YOLOv8 (AI model)
- scikit-learn (clustering)
- NumPy (math)
- Matplotlib (visualization)

**⏱️ Takes 5-10 minutes**

---

### Step 5: First-Time Model Download

**On first run, YOLOv8 will auto-download (~6MB):**
```bash
python app.py
```

**You'll see:**
```
📥 Downloading YOLO model (first time only, ~6MB)...
✓ Model ready
```

**This only happens once!**

---

### Step 6: Verify Installation

**Test that everything works:**
```bash
python -c "import cv2, ultralytics, sklearn, matplotlib; print('✅ All packages installed!')"
```

**Expected output:**
```
✅ All packages installed!
```

---

## 🚀 Running the Application

### Start the server:
```bash
python app.py
```

### Open browser:
```
http://localhost:5000
```

### Stop the server:
Press `Ctrl+C` in terminal

---

## 🐛 Troubleshooting

### Issue: "Python not found"
**Solution:**
- Make sure Python is in your PATH
- Try `python3` instead of `python`

### Issue: "pip not found"
**Solution:**
```bash
python -m ensurepip --upgrade
```

### Issue: "Permission denied"
**Solution (macOS/Linux):**
```bash
sudo pip install -r requirements.txt
```

### Issue: "No module named 'cv2'"
**Solution:**
```bash
pip uninstall opencv-python opencv-contrib-python
pip install opencv-python==4.8.1.78
```

### Issue: "CUDA out of memory" (GPU users)
**Solution:**
- Process shorter videos
- Or use CPU mode (slower but stable)

### Issue: "YOLOv8 download fails"
**Solution:**
- Check internet connection
- Manually download from [Ultralytics](https://github.com/ultralytics/assets/releases)
- Place `yolov8n.pt` in project folder

---

## ⚡ GPU Acceleration (Optional)

**For MUCH faster processing with NVIDIA GPU:**

### Check if you have CUDA GPU:
```bash
nvidia-smi
```

### Install CUDA-enabled PyTorch:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Verify GPU is detected:
```bash
python -c "import torch; print('GPU:', torch.cuda.is_available())"
```

**Expected:** `GPU: True`

---

## 🔄 Updating

### Update dependencies:
```bash
pip install -r requirements.txt --upgrade
```

### Update YOLOv8 model:
```bash
pip install ultralytics --upgrade
```

---

## 🗑️ Uninstallation

### Deactivate virtual environment:
```bash
deactivate
```

### Delete project folder:
- Simply delete the entire project folder
- All dependencies are contained within `venv/`

---

## 💡 Tips

1. **Always activate virtual environment** before running
2. **Keep `venv/` folder** - don't delete it!
3. **Don't upload `venv/` to Git** - it's huge (.gitignore handles this)
4. **Update packages regularly** for bug fixes

---

## 📞 Need Help?

- Check [README.md](README.md) for usage guide
- See [TROUBLESHOOTING.md](TROUBLESHOOTING.md) for common issues
- Open an issue on GitHub

---

**Installation Complete!** 🎉

Ready to analyze some football! ⚽
```
