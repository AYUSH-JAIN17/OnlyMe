import cv2
import numpy as np
import os


class OnlyMe:
    
    def __init__(self, owner_name="Owner", trainer_path=None):
        #owner_name: Name to display for the recognized owner
        #trainer_path: Path to trained LBPH model (trainer.yml)
        
        self.owner_name = owner_name
        self.owner_id = 1  # ID assigned during training
        
        # Default trainer path (relative to script location)
        if trainer_path is None:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            trainer_path = os.path.join(script_dir, "trainer", "trainer.yml")
        
        # Load LBPH Face Recognizer
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        if os.path.exists(trainer_path):
            self.recognizer.read(trainer_path)
            print(f"Model loaded: {trainer_path}")
        else:
            print(f"Model not found: {trainer_path}")
            self.recognizer = None
        
        # Haar Cascade face detector
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        # Settings
        self.confidence_threshold = 80  # Lower = stricter matching
        self.bg_blur_strength = 81      # Background blur (odd number)
        self.face_blur_strength = 51    # Stranger face blur (odd number)
        self.blur_mode = "blur"         # "blur" or "pixelate"
        self.show_indicators = True     # Show face boxes/labels
        
        # Smoothing
        self.last_owner_mask = None
    
    def _create_owner_mask(self, frame_shape, owner_faces):
        h, w = frame_shape[:2]
        mask = np.zeros((h, w), dtype=np.float32)
        
        for (x, y, fw, fh) in owner_faces:
            cx, cy = x + fw // 2, y + fh // 2
            radius_x = int(fw * 1.8)
            radius_y = int(fh * 2.8)
            cy_adjusted = cy + int(fh * 0.5)
            
            cv2.ellipse(mask, (cx, cy_adjusted), (radius_x, radius_y), 
                       0, 0, 360, 1.0, -1)
        
        mask = cv2.GaussianBlur(mask, (99, 99), 0)
        
        if self.last_owner_mask is not None:
            mask = cv2.addWeighted(mask, 0.7, self.last_owner_mask, 0.3, 0)
        self.last_owner_mask = mask.copy()
        
        return mask
    
    def _blur_face(self, frame, x, y, w, h):
        padding = 10
        x1, y1 = max(0, x - padding), max(0, y - padding)
        x2, y2 = min(frame.shape[1], x + w + padding), min(frame.shape[0], y + h + padding)
        
        roi = frame[y1:y2, x1:x2]
        
        if self.blur_mode == "blur":
            blurred = cv2.GaussianBlur(roi, (self.face_blur_strength, self.face_blur_strength), 30)
        else:
            small = cv2.resize(roi, (8, 8), interpolation=cv2.INTER_LINEAR)
            blurred = cv2.resize(small, (x2-x1, y2-y1), interpolation=cv2.INTER_NEAREST)
        
        frame[y1:y2, x1:x2] = blurred
        return frame
    
    def _draw_owner_indicator(self, frame, x, y, w, h):
        """Draw stylish indicator for recognized owner."""
        color, accent = (0, 255, 0), (0, 255, 255)
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        
        # Corner accents
        corner = min(20, w // 4)
        corners = [(x, y), (x+w, y), (x, y+h), (x+w, y+h)]
        for cx, cy in corners:
            dx = corner if cx == x else -corner
            dy = corner if cy == y else -corner
            cv2.line(frame, (cx, cy), (cx + dx, cy), accent, 3)
            cv2.line(frame, (cx, cy), (cx, cy + dy), accent, 3)
        
        # Name label
        cv2.rectangle(frame, (x, y-25), (x + len(self.owner_name)*12 + 20, y), (0, 180, 0), -1)
        cv2.putText(frame, self.owner_name, (x+5, y-7), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    def _draw_blocked_indicator(self, frame, x, y, w, h):
        """Draw indicator for blocked stranger."""
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
        
        label = "BLOCKED"
        size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
        lx = x + (w - size[0]) // 2
        ly = y + h // 2
        cv2.rectangle(frame, (lx-5, ly-15), (lx + size[0] + 5, ly + 5), (0, 0, 150), -1)
        cv2.putText(frame, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    
    def process_frame(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.2, minNeighbors=5, minSize=(60, 60)
        )
        
        owner_faces, stranger_faces = [], []
        
        # Classify faces
        for (x, y, fw, fh) in faces:
            is_owner = False
            if self.recognizer is not None:
                face_roi = gray[y:y+fh, x:x+fw]
                id, confidence = self.recognizer.predict(face_roi)
                if confidence < self.confidence_threshold and id == self.owner_id:
                    is_owner = True
            
            if is_owner:
                owner_faces.append((x, y, fw, fh))
            else:
                stranger_faces.append((x, y, fw, fh))
        
        # Create blurred background
        blurred_bg = cv2.GaussianBlur(frame, (self.bg_blur_strength, self.bg_blur_strength), 0)
        
        # Blend owner faces with blurred background
        if owner_faces:
            mask = self._create_owner_mask(frame.shape, owner_faces)
            mask_3d = np.stack([mask] * 3, axis=-1)
            output = (frame * mask_3d + blurred_bg * (1 - mask_3d)).astype(np.uint8)
        else:
            output = blurred_bg.copy()
            self.last_owner_mask = None
        
        for face in stranger_faces:
            output = self._blur_face(output, *face)
            if self.show_indicators:
                self._draw_blocked_indicator(output, *face)
        
        # Draw owner indicators
        if self.show_indicators:
            for face in owner_faces:
                self._draw_owner_indicator(output, *face)
        
        return output, len(owner_faces), len(stranger_faces)
    
    def run(self):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Could not open webcam")
            return
        
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        window = "OnlyMe - Privacy Camera"
        cv2.namedWindow(window)
        
        # Trackbars
        cv2.createTrackbar('BG Blur', window, 81, 99,
                          lambda v: setattr(self, 'bg_blur_strength', v if v % 2 == 1 else v + 1))
        cv2.createTrackbar('Threshold', window, self.confidence_threshold, 100,
                          lambda v: setattr(self, 'confidence_threshold', max(30, v)))
        
        self._print_instructions()
        
        screenshot_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)  # Mirror
            output, owner_count, stranger_count = self.process_frame(frame)
            
            # Draw info panel
            self._draw_info_panel(output, owner_count, stranger_count)
            
            cv2.imshow(window, output)
            
            # Handle keyboard
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == ord('Q'):
                break
            elif key == ord('b') or key == ord('B'):
                self.blur_mode = "pixelate" if self.blur_mode == "blur" else "blur"
                print(f"Mode: {self.blur_mode}")
            elif key == ord('i') or key == ord('I'):
                self.show_indicators = not self.show_indicators
            elif key == ord('s') or key == ord('S'):
                screenshot_count += 1
                filename = f"onlyme_capture_{screenshot_count}.jpg"
                cv2.imwrite(filename, output)
                print(f"Saved: {filename}")
        
        cap.release()
        cv2.destroyAllWindows()
        print("OnlyMe closed")
    
    def _draw_info_panel(self, frame, owner_count, stranger_count):
        #Draw semi-transparent info panel on frame
        h, w = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (5, 5), (320, 90), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
        
        # Title
        cv2.putText(frame, "OnlyMe", (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
        
        # Status
        if owner_count > 0:
            status = f"You: VISIBLE | Blocked: {stranger_count}"
            color = (0, 255, 0)
        elif stranger_count > 0:
            status = f"You: NOT FOUND | Blocking: {stranger_count}"
            color = (0, 165, 255)
        else:
            status = "No faces - Background blurred"
            color = (150, 150, 150)
        
        cv2.putText(frame, status, (15, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
        cv2.putText(frame, f"Mode: {self.blur_mode.upper()} | Blur: {self.bg_blur_strength}",
                   (15, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
        cv2.putText(frame, "Q=Quit | B=Mode | I=Indicators | S=Save",
                   (15, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (140, 140, 140), 1)
    
    def _print_instructions(self):
        print("\nOnlyMe - Privacy Camera")
        print(f"Owner: {self.owner_name}")
        print("Controls: Q=Quit, B=Mode, I=Indicators, S=Screenshot\n")


def main():
    app = OnlyMe(owner_name="Ayush")
    app.run()


if __name__ == "__main__":
    main()
