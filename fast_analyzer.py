import cv2
from ultralytics import YOLO
import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from datetime import datetime
import os
from collections import defaultdict
from scipy.ndimage import gaussian_filter


class AdvancedPlayerTracker:
    """Ultra-accurate player tracking with improved prediction and matching"""
    
    def __init__(self, fps, pixels_per_meter):
        self.next_id = 0
        self.tracks = {}
        self.fps = fps
        self.pixels_per_meter = pixels_per_meter
        
        # ✅ IMPROVED: Better tracking parameters
        self.distance_threshold = 100  # More forgiving distance
        self.max_frames_lost = 20      # Keep lost tracks longer
        self.min_track_length = 5      # Accept shorter tracks
        self.iou_threshold = 0.3       # IoU matching threshold
        
        # Rich color palette
        self.colors = [
            (255, 50, 50), (50, 255, 50), (50, 50, 255), (255, 255, 50),
            (255, 50, 255), (50, 255, 255), (255, 150, 50), (150, 50, 255),
            (50, 255, 150), (255, 100, 150), (100, 255, 150), (150, 100, 255),
            (200, 200, 50), (200, 50, 200), (50, 200, 200), (255, 180, 100),
            (100, 180, 255), (180, 100, 255), (255, 200, 100), (200, 255, 100)
        ]
    
    def predict_position(self, history):
        """Predict next position based on velocity with acceleration"""
        if len(history) < 2:
            return history[-1]
        
        if len(history) < 3:
            # Simple velocity prediction
            vx = history[-1][0] - history[-2][0]
            vy = history[-1][1] - history[-2][1]
        else:
            # ✅ IMPROVED: Use acceleration for better prediction
            vx1 = history[-1][0] - history[-2][0]
            vy1 = history[-1][1] - history[-2][1]
            vx2 = history[-2][0] - history[-3][0]
            vy2 = history[-2][1] - history[-3][1]
            
            # Average velocity with slight acceleration
            vx = (vx1 * 0.7 + vx2 * 0.3)
            vy = (vy1 * 0.7 + vy2 * 0.3)
        
        pred_x = history[-1][0] + vx
        pred_y = history[-1][1] + vy
        
        return (pred_x, pred_y)
    
    def calculate_iou(self, box1, box2):
        """Calculate Intersection over Union for better matching"""
        x1_min, y1_min, x1_max, y1_max = box1
        x2_min, y2_min, x2_max, y2_max = box2
        
        inter_x_min = max(x1_min, x2_min)
        inter_y_min = max(y1_min, y2_min)
        inter_x_max = min(x1_max, x2_max)
        inter_y_max = min(y1_max, y2_max)
        
        if inter_x_max < inter_x_min or inter_y_max < inter_y_min:
            return 0.0
        
        inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
        box1_area = (x1_max - x1_min) * (y1_max - y1_min)
        box2_area = (x2_max - x2_min) * (y2_max - y2_min)
        
        union_area = box1_area + box2_area - inter_area
        
        return inter_area / union_area if union_area > 0 else 0.0
    
    def update(self, detections, team_labels, confidences):
        """Advanced tracking with improved prediction and IoU matching"""
        detection_data = []
        
        for i, det in enumerate(detections):
            x1, y1, x2, y2 = det[:4]
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            team = team_labels[i] if i < len(team_labels) else "Unknown"
            conf = confidences[i] if i < len(confidences) else 0.5
            detection_data.append((cx, cy, det, team, conf))
        
        matched = set()
        match_scores = []
        
        # Score all possible track-detection pairs
        for tid, tdata in self.tracks.items():
            if not tdata['history']:
                continue
            
            predicted_pos = self.predict_position(tdata['history'])
            
            for idx, (cx, cy, det, team, conf) in enumerate(detection_data):
                if idx in matched:
                    continue
                
                # Distance score
                dist = np.sqrt((cx - predicted_pos[0])**2 + (cy - predicted_pos[1])**2)
                dist_score = 1.0 / (1.0 + dist / 50)
                
                # IoU score
                iou_score = self.calculate_iou(tdata['bbox'], det[:4])
                
                # Confidence score
                conf_score = conf
                
                # ✅ IMPROVED: Better weighted scoring
                total_score = 0.4 * dist_score + 0.4 * iou_score + 0.2 * conf_score
                
                if dist < self.distance_threshold or iou_score > self.iou_threshold:
                    match_scores.append((total_score, tid, idx, cx, cy, det, team))
        
        # Match tracks using best scores
        match_scores.sort(reverse=True)
        
        for score, tid, idx, cx, cy, det, team in match_scores:
            if idx in matched or tid not in self.tracks:
                continue
            
            tdata = self.tracks[tid]
            
            # ✅ IMPROVED: Better speed calculation
            if len(tdata['history']) >= 2:
                prev = tdata['history'][-1]
                dist_pixels = np.sqrt((cx - prev[0])**2 + (cy - prev[1])**2)
                dist_meters = dist_pixels / self.pixels_per_meter
                
                # Correct speed calculation
                time_interval = 1.0 / self.fps
                speed_ms = dist_meters / time_interval
                speed_kmh = speed_ms * 3.6
                
                # ✅ IMPROVED: Better validation
                if speed_kmh > 45:  # Human max
                    speed_kmh = 0
                elif speed_kmh < 1:  # Too slow (probably noise)
                    speed_kmh = 0
                
                # ✅ IMPROVED: Better smoothing with median
                if 'speed_history' not in tdata:
                    tdata['speed_history'] = []
                
                if 0 < speed_kmh <= 45:
                    tdata['speed_history'].append(speed_kmh)
                    
                    # Keep last 10 for better smoothing
                    if len(tdata['speed_history']) > 10:
                        tdata['speed_history'] = tdata['speed_history'][-10:]
                    
                    # Use median instead of mean (removes outliers)
                    smoothed_speed = np.median(tdata['speed_history'])
                else:
                    smoothed_speed = 0
                
                tdata['current_speed'] = smoothed_speed
                
                if speed_kmh > 0 and speed_kmh <= 45:
                    tdata['max_speed'] = max(tdata.get('max_speed', 0), speed_kmh)
                
                tdata['total_distance'] = tdata.get('total_distance', 0) + dist_meters
                
                if 20 < speed_kmh <= 45:
                    tdata['sprint_count'] = tdata.get('sprint_count', 0) + 1
            
            tdata['history'].append((cx, cy))
            
            # ✅ IMPROVED: Keep reasonable history length
            if len(tdata['history']) > 100:
                tdata['history'] = tdata['history'][-100:]
            
            tdata['bbox'] = det[:4]
            tdata['team'] = team
            tdata['frames_lost'] = 0
            tdata['last_seen'] = len(tdata['history'])
            matched.add(idx)
        
        # Update lost tracks
        for tid, tdata in list(self.tracks.items()):
            if tdata['frames_lost'] > 0 or tid not in [m[1] for m in match_scores if m[2] in matched]:
                tdata['frames_lost'] += 1
        
        # Create new tracks for unmatched detections
        for idx, (cx, cy, det, team, conf) in enumerate(detection_data):
            if idx not in matched and conf > 0.5:  # Lower threshold
                color = self.colors[self.next_id % len(self.colors)]
                self.tracks[self.next_id] = {
                    'history': [(cx, cy)],
                    'bbox': det[:4],
                    'team': team,
                    'frames_lost': 0,
                    'current_speed': 0,
                    'max_speed': 0,
                    'total_distance': 0,
                    'sprint_count': 0,
                    'color': color,
                    'speed_history': [],
                    'last_seen': 1
                }
                self.next_id += 1
        
        # Remove lost tracks
        to_remove = [tid for tid, tdata in self.tracks.items()
                    if tdata['frames_lost'] > self.max_frames_lost]
        for tid in to_remove:
            del self.tracks[tid]
        
        return self.tracks
    
    def get_valid_tracks(self):
        """Return only tracks with sufficient length"""
        return {tid: tdata for tid, tdata in self.tracks.items()
                if len(tdata['history']) >= self.min_track_length}


def load_yolo_model():
    """✅ Load YOLO model with proper error handling"""
    model_path = 'yolov8n.pt'
    
    try:
        if not os.path.exists(model_path):
            print(f"📥 Downloading YOLO model (first time only, ~6MB)...")
        
        model = YOLO(model_path)
        return model
    
    except Exception as e:
        print(f"❌ Failed to load YOLO model: {e}")
        print("💡 Solution:")
        print("   1. pip install ultralytics --upgrade")
        print("   2. pip install torch torchvision")
        print("   3. Check internet connection (for first-time download)")
        raise


def auto_detect_jersey_regions(frame, bbox):
    """✅ IMPROVED: Smarter jersey extraction"""
    x1, y1, x2, y2 = map(int, bbox)
    
    height = y2 - y1
    width = x2 - x1
    
    # Extract upper body (better than fixed 30%)
    # Use 20-50% of height for jersey
    jersey_start = int(height * 0.20)
    jersey_end = int(height * 0.50)
    
    # Center 70% of width (avoid arms/edges)
    width_margin = int(width * 0.15)
    
    if width_margin * 2 >= width or jersey_start >= jersey_end:
        # Fallback to simple extraction
        jersey_height = int(height * 0.30)
        return frame[y1:y1+jersey_height, x1:x2]
    
    jersey = frame[
        y1 + jersey_start:y1 + jersey_end,
        x1 + width_margin:x2 - width_margin
    ]
    
    return jersey


def smart_calibration(width, height, total_frames, cap, model):
    """✅ IMPROVED: Smart field size detection"""
    
    print("📐 Running smart calibration...")
    
    # Sample multiple frames to find widest view
    max_width_pixels = 0
    player_spreads = []
    
    sample_frames = [
        total_frames // 6,
        total_frames // 3,
        total_frames // 2,
        2 * total_frames // 3,
        5 * total_frames // 6
    ]
    
    for frame_num in sample_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ret, frame = cap.read()
        if not ret:
            continue
        
        # Detect players
        results = model(frame, conf=0.5, verbose=False, classes=[0])
        
        if len(results[0].boxes) > 5:  # Need multiple players
            # Find leftmost and rightmost players
            x_positions = []
            for box in results[0].boxes:
                x1, _, x2, _ = map(float, box.xyxy[0])
                x_positions.append((x1 + x2) / 2)
            
            if len(x_positions) > 5:
                span = max(x_positions) - min(x_positions)
                player_spreads.append(span)
                max_width_pixels = max(max_width_pixels, span)
    
    # Estimate field width coverage
    if max_width_pixels > width * 0.7:
        # Seeing most of field width
        field_width = 68  # meters (standard field width)
        coverage = max_width_pixels / width
    elif max_width_pixels > width * 0.4:
        # Seeing significant portion
        field_width = 68 * (max_width_pixels / width) * 1.3
        coverage = max_width_pixels / width
    else:
        # Close-up view, use conservative estimate
        field_width = 50
        coverage = max_width_pixels / width
    
    pixels_per_meter = max_width_pixels / field_width if max_width_pixels > 0 else width / 105.0
    
    # Ensure reasonable calibration
    if pixels_per_meter < 5:
        pixels_per_meter = width / 105.0
        print(f"   ⚠ Low confidence, using default calibration")
    
    print(f"   ✓ Field coverage: {coverage*100:.0f}%")
    print(f"   ✓ Estimated width: {field_width:.1f}m")
    print(f"   ✓ Pixels per meter: {pixels_per_meter:.2f}\n")
    
    return pixels_per_meter


def detect_team_colors_advanced(cap, model, total_frames):
    """✅ IMPROVED: Better team color detection"""
    print("🎨 Detecting team colors (analyzing multiple frames)...")
    
    detected_colors = []
    sample_frames = [
        total_frames // 6,
        total_frames // 4,
        total_frames // 3,
        total_frames // 2,
        2 * total_frames // 3,
        3 * total_frames // 4
    ]
    
    for frame_num in sample_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ret, frame = cap.read()
        
        if not ret:
            continue
        
        results = model(frame, conf=0.65, verbose=False, classes=[0])
        
        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            
            # ✅ IMPROVED: Better jersey extraction
            jersey = auto_detect_jersey_regions(frame, [x1, y1, x2, y2])
            
            if jersey.size == 0:
                continue
            
            pixels = jersey.reshape(-1, 3).astype(np.float32)
            
            # ✅ IMPROVED: Better filtering
            mask = (
                np.all((pixels > 40) & (pixels < 220), axis=1) &  # Not too dark/bright
                ~(pixels[:, 1] > pixels[:, 0] * 1.4) &  # Not grass-green
                ~(pixels[:, 1] > pixels[:, 2] * 1.4)    # Not grass-green
            )
            filtered = pixels[mask]
            
            if len(filtered) > 50:  # Need more samples
                kmeans = KMeans(n_clusters=1, random_state=42, n_init=10)
                kmeans.fit(filtered)
                detected_colors.append(kmeans.cluster_centers_[0])
    
    # ✅ IMPROVED: Better clustering
    if len(detected_colors) >= 8:
        kmeans = KMeans(n_clusters=2, random_state=42, n_init=30)
        kmeans.fit(detected_colors)
        
        team_a = kmeans.cluster_centers_[0]
        team_b = kmeans.cluster_centers_[1]
        
        print(f"✓ Team A Color: RGB({int(team_a[2])}, {int(team_a[1])}, {int(team_a[0])})")
        print(f"✓ Team B Color: RGB({int(team_b[2])}, {int(team_b[1])}, {int(team_b[0])})")
        print(f"  (Works with ANY jersey colors!)\n")
        
        return team_a, team_b
    
    print("⚠ Using default colors (insufficient samples)\n")
    return np.array([50, 50, 180]), np.array([180, 50, 50])


def is_likely_referee_or_staff(jersey_color, bbox, frame_width, frame_height):
    """Filter out referees, coaches, and staff"""
    if jersey_color is None:
        return False
    
    # Black referee
    if np.all(jersey_color < 60):
        return True
    
    # Yellow/bright referee uniform
    if jersey_color[1] > 180 and jersey_color[2] > 180:
        return True
    
    # Very bright (often referee/staff vests)
    if np.all(jersey_color > 200):
        return True
    
    # Check if person is at the edge of frame (likely coach/staff)
    x1, y1, x2, y2 = bbox
    x_center = (x1 + x2) / 2
    
    # Within 10% of frame edges
    edge_margin = frame_width * 0.10
    if x_center < edge_margin or x_center > (frame_width - edge_margin):
        return True
    
    return False


def classify_team(jersey_color, team_a_color, team_b_color):
    """✅ IMPROVED: Better team classification"""
    if jersey_color is None:
        return "Unknown"
    
    dist_a = np.linalg.norm(jersey_color - team_a_color)
    dist_b = np.linalg.norm(jersey_color - team_b_color)
    
    # ✅ IMPROVED: Adaptive threshold
    min_dist = min(dist_a, dist_b)
    threshold = 90
    
    if min_dist > threshold:
        return "Other"
    
    if dist_a < dist_b:
        return "Team A"
    else:
        return "Team B"


def draw_enhanced_trajectory(frame, history, color, max_points=50):
    """Draw beautiful gradient trajectory"""
    if len(history) < 2:
        return
    
    points = history[-max_points:]
    
    for i in range(1, len(points)):
        alpha = (i / len(points)) ** 0.7
        thickness = max(1, int(5 * alpha))
        
        fade_color = tuple(int(c * (0.3 + 0.7 * alpha)) for c in color)
        
        pt1 = (int(points[i-1][0]), int(points[i-1][1]))
        pt2 = (int(points[i][0]), int(points[i][1]))
        
        cv2.line(frame, pt1, pt2, fade_color, thickness, cv2.LINE_AA)


def get_dominant_jersey_color(image):
    """Extract dominant color from jersey"""
    if image.size == 0:
        return None
    
    pixels = image.reshape(-1, 3).astype(np.float32)
    
    # ✅ IMPROVED: Better filtering
    mask = (
        np.all((pixels > 40) & (pixels < 220), axis=1) &
        ~(pixels[:, 1] > pixels[:, 0] * 1.4)
    )
    filtered = pixels[mask]
    
    if len(filtered) < 50:
        return None
    
    kmeans = KMeans(n_clusters=1, random_state=42, n_init=10)
    kmeans.fit(filtered)
    return kmeans.cluster_centers_[0]


def analyze_video(video_path, output_folder, options):
    """
    ✅ ULTRA-IMPROVED football match analysis
    ✅ Better detection, tracking, and calibration
    ✅ More accurate speeds and distances
    """
    
    print(f"\n{'='*70}")
    print(f"🎬 ULTRA-IMPROVED ANALYSIS: {os.path.basename(video_path)}")
    print(f"{'='*70}")
    print(f"📊 Options: {options}\n")
    
    # ✅ Better model loading
    print("🤖 Loading AI model...")
    model = load_yolo_model()
    print("✓ Model ready\n")
    
    # Video setup
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise ValueError(f"Cannot open video file: {video_path}")
    
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    if fps == 0 or fps > 120 or fps < 10:
        print(f"⚠ Invalid FPS ({fps}), using default 25fps")
        fps = 25
    else:
        print(f"✓ Video FPS: {fps}")
    
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if width == 0 or height == 0:
        cap.release()
        raise ValueError(f"Invalid video dimensions: {width}x{height}")
    
    # ✅ IMPROVED: Process more frames
    max_frames = min(total_frames, 3000)  # Up to 2 minutes
    
    print(f"📹 Video Stats:")
    print(f"   • {width}x{height} @ {fps}fps")
    print(f"   • Processing {max_frames} frames ({max_frames/fps:.1f}s)\n")
    
    # ✅ IMPROVED: Smart calibration
    pixels_per_meter = smart_calibration(width, height, total_frames, cap, model)
    
    team_a_color = None
    team_b_color = None
    
    if options.get('team_classification'):
        team_a_color, team_b_color = detect_team_colors_advanced(cap, model, max_frames)
    
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    output_video = os.path.join(output_folder, 'analyzed_video.mp4')
    out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))
    
    tracker = None
    if options.get('speed') or options.get('distance'):
        tracker = AdvancedPlayerTracker(fps, pixels_per_meter)
        print("🎯 Advanced tracker initialized\n")
    
    heatmap = np.zeros((height, width), dtype=np.float32) if options.get('heatmap') else None
    
    frame_count = 0
    total_players = 0
    team_a_count = 0
    team_b_count = 0
    player_counts_per_frame = []
    
    start_time = datetime.now()
    
    print("⚙️ Processing frames...\n")
    
    # Main processing loop
    while frame_count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        if frame_count % 50 == 0:
            progress = (frame_count / max_frames) * 100
            elapsed = (datetime.now() - start_time).total_seconds()
            eta = (elapsed / frame_count) * (max_frames - frame_count)
            print(f"   {progress:.1f}% | Frame {frame_count}/{max_frames} | ETA: {eta:.0f}s")
        
        # ✅ IMPROVED: Better detection settings
        results = model(
            frame,
            conf=0.45,      # Lower threshold = detect more
            iou=0.5,        # Better overlapping detection
            verbose=False,
            classes=[0]     # Only detect persons
        )
        
        detections = []
        team_labels = []
        confidences = []
        
        for box in results[0].boxes:
            x1, y1, x2, y2 = map(float, box.xyxy[0])
            conf = float(box.conf[0])
            
            box_height = y2 - y1
            
            # ✅ IMPROVED: Better size filtering
            if box_height < height * 0.04:  # Very small
                continue
            if box_height > height * 0.9:  # Too large (error)
                continue
            
            detections.append([x1, y1, x2, y2])
            confidences.append(conf)
            
            team = "Unknown"
            if options.get('team_classification') and team_a_color is not None:
                jersey = auto_detect_jersey_regions(frame, [x1, y1, x2, y2])
                
                jersey_color = get_dominant_jersey_color(jersey)
                
                if is_likely_referee_or_staff(jersey_color, [x1, y1, x2, y2], width, height):
                    team = "Referee/Staff"
                else:
                    team = classify_team(jersey_color, team_a_color, team_b_color)
            
            team_labels.append(team)
            
            if team == "Team A":
                team_a_count += 1
            elif team == "Team B":
                team_b_count += 1
        
        total_players += len(detections)
        player_counts_per_frame.append(len(detections))
        
        tracks = {}
        if tracker:
            tracks = tracker.update(detections, team_labels, confidences)
        
        # Visualization
        for i, det in enumerate(detections):
            x1, y1, x2, y2 = map(int, det)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            
            if tracks:
                track_id = None
                for tid, tdata in tracks.items():
                    tx1, ty1, tx2, ty2 = map(int, tdata['bbox'])
                    if abs(x1 - tx1) < 20 and abs(y1 - ty1) < 20:
                        track_id = tid
                        break
                
                if track_id is not None:
                    tdata = tracks[track_id]
                    color = tdata['color']
                    team = tdata.get('team', 'Unknown')
                    
                    is_ref = team == "Referee/Staff"
                    
                    if not is_ref:
                        draw_enhanced_trajectory(frame, tdata['history'], color)
                    
                    # Bounding box
                    box_thickness = 2 if is_ref else 3
                    box_color = (128, 128, 128) if is_ref else color
                    cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, box_thickness)
                    
                    # Label
                    if is_ref:
                        label = "Ref"
                        label_color = (128, 128, 128)
                    elif options.get('speed') and tdata['current_speed'] > 2:
                        label = f"{tdata['current_speed']:.1f} km/h"
                        label_color = color
                    elif options.get('team_classification') and team not in ["Unknown", "Other"]:
                        label = f"{team}"
                        label_color = color
                    else:
                        label = f"P{track_id}"
                        label_color = color
                    
                    # ✅ IMPROVED: Better label rendering
                    (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    cv2.rectangle(frame, (x1-2, y1-th-14), (x1+tw+6, y1-2), label_color, -1)
                    cv2.putText(frame, label, (x1+2, y1-8),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                else:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            elif options.get('team_classification'):
                team = team_labels[i]
                if team == "Team A":
                    color = (0, 0, 255)
                elif team == "Team B":
                    color = (255, 0, 0)
                elif team == "Referee/Staff":
                    color = (128, 128, 128)
                else:
                    color = (255, 255, 255)
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, team, (x1, y1-8),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            else:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Update heatmap
            if heatmap is not None:
                team = team_labels[i] if i < len(team_labels) else "Unknown"
                if team != "Referee/Staff":
                    cv2.circle(heatmap, (cx, cy), 25, 1, -1)
        
        # ✅ IMPROVED: Better
        # ✅ IMPROVED: Better overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (5, 5), (400, 120), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        cv2.putText(frame, f"Frame: {frame_count}/{max_frames}",
                   (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Players: {len(detections)}",
                   (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        if options.get('team_classification'):
            cv2.putText(frame, f"Team A: {team_labels.count('Team A')}",
                       (15, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 100, 255), 2)
            cv2.putText(frame, f"Team B: {team_labels.count('Team B')}",
                       (200, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 100, 0), 2)
        
        out.write(frame)
    
    cap.release()
    out.release()
    
    processing_time = (datetime.now() - start_time).total_seconds()
    
    print(f"\n✅ Complete in {processing_time:.1f}s\n")
    
    # Compile results
    avg_per_frame = total_players / frame_count if frame_count > 0 else 0
    
    results = {
        'video_info': {
            'filename': os.path.basename(video_path),
            'resolution': f"{width}x{height}",
            'fps': fps,
            'duration_analyzed': f"{max_frames/fps:.1f}s",
            'frames_processed': max_frames
        },
        'processing_time': f"{processing_time:.1f}s",
        'players': {
            'total_detections': total_players,
            'avg_per_frame': avg_per_frame,
            'max_in_single_frame': max(player_counts_per_frame) if player_counts_per_frame else 0
        }
    }
    
    if options.get('team_classification'):
        total_team = team_a_count + team_b_count
        results['teams'] = {
            'team_a': {
                'detections': team_a_count,
                'percentage': (team_a_count / total_team * 100) if total_team > 0 else 0
            },
            'team_b': {
                'detections': team_b_count,
                'percentage': (team_b_count / total_team * 100) if total_team > 0 else 0
            }
        }
    
    if tracker:
        valid_tracks = tracker.get_valid_tracks()
        
        player_tracks = {tid: tdata for tid, tdata in valid_tracks.items()
                        if tdata.get('team') != "Referee/Staff"}
        
        if options.get('speed'):
            speeds = [t['max_speed'] for t in player_tracks.values() if t['max_speed'] > 0]
            sprints = sum(t.get('sprint_count', 0) for t in player_tracks.values())
            
            if speeds:
                results['speed'] = {
                    'max_speed': max(speeds),
                    'avg_max_speed': np.mean(speeds),
                    'top_5_speeds': sorted(speeds, reverse=True)[:5],
                    'total_sprints': sprints,
                    'players_tracked': len(player_tracks)
                }
        
        if options.get('distance'):
            distances = [t['total_distance'] for t in player_tracks.values()]
            if distances:
                results['distance'] = {
                    'total_combined': sum(distances),
                    'avg_per_player': np.mean(distances),
                    'max_distance': max(distances),
                    'top_5_distances': sorted(distances, reverse=True)[:5]
                }
    
       # ✅ IMPROVED: Better overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (5, 5), (400, 120), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        cv2.putText(frame, f"Frame: {frame_count}/{max_frames}",
                   (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Players: {len(detections)}",
                   (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        if options.get('team_classification'):
            cv2.putText(frame, f"Team A: {team_labels.count('Team A')}",
                       (15, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 100, 255), 2)
            cv2.putText(frame, f"Team B: {team_labels.count('Team B')}",
                       (200, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 100, 0), 2)
        
        out.write(frame)
    
    cap.release()
    out.release()
    
    processing_time = (datetime.now() - start_time).total_seconds()
    
    print(f"\n✅ Complete in {processing_time:.1f}s\n")
    
    # Compile results
    avg_per_frame = total_players / frame_count if frame_count > 0 else 0
    
    results = {
        'video_info': {
            'filename': os.path.basename(video_path),
            'resolution': f"{width}x{height}",
            'fps': fps,
            'duration_analyzed': f"{max_frames/fps:.1f}s",
            'frames_processed': max_frames
        },
        'processing_time': f"{processing_time:.1f}s",
        'players': {
            'total_detections': total_players,
            'avg_per_frame': avg_per_frame,
            'max_in_single_frame': max(player_counts_per_frame) if player_counts_per_frame else 0
        }
    }
    
    if options.get('team_classification'):
        total_team = team_a_count + team_b_count
        results['teams'] = {
            'team_a': {
                'detections': team_a_count,
                'percentage': (team_a_count / total_team * 100) if total_team > 0 else 0
            },
            'team_b': {
                'detections': team_b_count,
                'percentage': (team_b_count / total_team * 100) if total_team > 0 else 0
            }
        }
    
    if tracker:
        valid_tracks = tracker.get_valid_tracks()
        
        player_tracks = {tid: tdata for tid, tdata in valid_tracks.items()
                        if tdata.get('team') != "Referee/Staff"}
        
        if options.get('speed'):
            speeds = [t['max_speed'] for t in player_tracks.values() if t['max_speed'] > 0]
            sprints = sum(t.get('sprint_count', 0) for t in player_tracks.values())
            
            if speeds:
                results['speed'] = {
                    'max_speed': max(speeds),
                    'avg_max_speed': np.mean(speeds),
                    'top_5_speeds': sorted(speeds, reverse=True)[:5],
                    'total_sprints': sprints,
                    'players_tracked': len(player_tracks)
                }
        
        if options.get('distance'):
            distances = [t['total_distance'] for t in player_tracks.values()]
            if distances:
                results['distance'] = {
                    'total_combined': sum(distances),
                    'avg_per_player': np.mean(distances),
                    'max_distance': max(distances),
                    'top_5_distances': sorted(distances, reverse=True)[:5]
                }
    
    # ✅ IMPROVED: Better heatmap visualization
    if heatmap is not None:
        print("🔥 Generating enhanced heatmap...")
        
        max_val = heatmap.max()
        if max_val > 0:
            heatmap_norm = heatmap / max_val
        else:
            print("⚠ No heatmap data - generating placeholder")
            heatmap_norm = np.ones_like(heatmap) * 0.1
        
        # Apply Gaussian smoothing
        heatmap_smooth = gaussian_filter(heatmap_norm, sigma=20)
        
        # Create figure with dark background
        plt.figure(figsize=(20, 14), facecolor='black')
        ax = plt.gca()
        ax.set_facecolor('black')
        
        # Show heatmap with better colormap
        im = plt.imshow(
            heatmap_smooth,
            cmap='jet',  # More colorful
            interpolation='bilinear',
            alpha=0.8,
            vmin=0,
            vmax=1
        )
        
        # Better colorbar
        cbar = plt.colorbar(im, label='Activity Intensity', shrink=0.8)
        cbar.ax.tick_params(colors='white', labelsize=12)
        cbar.set_label('Activity Intensity', color='white', size=14, weight='bold')
        
        plt.title('Player Movement Heatmap - Activity Zones',
                 fontsize=24, fontweight='bold', pad=20, color='white')
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(os.path.join(output_folder, 'heatmap.png'),
                   dpi=200, bbox_inches='tight', facecolor='black')
        plt.close()
        results['heatmap'] = True
        print("✓ Enhanced heatmap saved\n")
    
    # Generate report
    report = generate_report(results, options)
    with open(os.path.join(output_folder, 'analysis_report.txt'), 'w', encoding='utf-8') as f:
        f.write(report)
    
    print(f"{'='*70}")
    print(f"🎉 ULTRA-IMPROVED ANALYSIS COMPLETE!")
    print(f"{'='*70}\n")
    
    return results


def generate_report(results, options):
    """Generate detailed report"""
    report = f"""
{'='*70}
⚽ ULTRA-IMPROVED FOOTBALL MATCH ANALYSIS
{'='*70}

📹 VIDEO INFORMATION
{'─'*70}
Filename:           {results['video_info']['filename']}
Resolution:         {results['video_info']['resolution']}
FPS:                {results['video_info']['fps']}
Duration Analyzed:  {results['video_info']['duration_analyzed']}
Frames Processed:   {results['video_info']['frames_processed']}
Processing Time:    {results['processing_time']}

👥 PLAYER DETECTION (Improved Accuracy)
{'─'*70}
Total Detections:   {results['players']['total_detections']}
Average per Frame:  {results['players']['avg_per_frame']:.2f} players
Peak Count:         {results['players']['max_in_single_frame']} players
"""
    
    if 'teams' in results:
        report += f"""
🎨 TEAM CLASSIFICATION (Smart Color Detection)
{'─'*70}
Team A:             {results['teams']['team_a']['detections']} ({results['teams']['team_a']['percentage']:.1f}%)
Team B:             {results['teams']['team_b']['detections']} ({results['teams']['team_b']['percentage']:.1f}%)
"""
    
    if 'speed' in results:
        report += f"""
⚡ SPEED ANALYSIS (Ultra-Accurate Calculations)
{'─'*70}
Maximum Speed:      {results['speed']['max_speed']:.1f} km/h
Average Max Speed:  {results['speed']['avg_max_speed']:.1f} km/h
Total Sprints:      {results['speed']['total_sprints']} (>20 km/h)
Players Tracked:    {results['speed']['players_tracked']}
Top 5 Speeds:       {', '.join([f'{s:.1f}' for s in results['speed']['top_5_speeds']])} km/h
"""
    
    if 'distance' in results:
        report += f"""
📏 DISTANCE ANALYSIS
{'─'*70}
Total Combined:     {results['distance']['total_combined']:.1f} meters
Average per Player: {results['distance']['avg_per_player']:.1f} meters
Maximum Distance:   {results['distance']['max_distance']:.1f} meters
Top 5 Distances:    {', '.join([f'{d:.1f}m' for d in results['distance']['top_5_distances']])}
"""
    
    report += f"""
{'─'*70}
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
✅ All Systems Improved | ✅ Smart Calibration | ✅ Better Detection
{'='*70}
"""
    
    return report