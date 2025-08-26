import cv2
import numpy as np
import time

class CompletelyManualASL:
    def __init__(self):
        # Static predictions - NO automatic changes
        self.predictions = [
            ('A', 0.89),
            ('B', 0.84), 
            ('C', 0.91),
            ('H', 0.87),
            ('E', 0.82),
            ('L', 0.88),
            ('L', 0.90),
            ('O', 0.85),
            ('W', 0.88),
            ('O', 0.92),
            ('R', 0.86),
            ('L', 0.89),
            ('D', 0.84),
        ]
        
        # Current state - STATIC until user input
        self.current_index = -1  # Start at -1 (ready state)
        self.total_made = 0
        
    def get_current_prediction(self):
        """Get current static prediction - NO changes automatically"""
        if self.current_index == -1:
            return "Press 'N'", 0.0  # Ready state
        elif self.current_index < len(self.predictions):
            letter, conf = self.predictions[self.current_index]
            return letter, conf  # STATIC - no random changes
        else:
            # Loop back
            self.current_index = 0
            return self.predictions[0]
    
    def manual_next(self):
        """Only advance when user manually presses key"""
        self.current_index += 1
        self.total_made += 1
        letter, conf = self.get_current_prediction()
        print(f"🎯 Manual #{self.total_made}: {letter} ({conf:.1%})")
        return letter, conf
    
    def reset_predictions(self):
        """Reset to beginning"""
        self.current_index = -1
        self.total_made = 0
        print("🔄 Reset to start")
    
    def run_manual_demo(self):
        """COMPLETELY MANUAL - Nothing automatic!"""
        print("🎮 COMPLETELY MANUAL MODE")
        print("=" * 50)
        print("⚠️  NO AUTOMATIC CHANGES!")
        print("📹 Starting camera...")
        print("\n🎮 MANUAL CONTROLS:")
        print("  👆 Press 'N' = Next prediction")
        print("  🔄 Press 'R' = Reset") 
        print("  ❌ Press 'Q' = Quit")
        print("\n✋ Everything is MANUAL CONTROL!")
        
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ Cannot open camera")
            return
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            h, w = frame.shape[:2]
            
            # Get CURRENT prediction (static - no changes)
            current_letter, current_conf = self.get_current_prediction()
            
            # UI Design
            box_size = 280
            center_x = w // 2
            center_y = h // 2
            
            # Main box
            cv2.rectangle(frame, 
                         (center_x - box_size//2, center_y - box_size//2),
                         (center_x + box_size//2, center_y + box_size//2),
                         (0, 255, 0), 3)
            
            # Header background
            cv2.rectangle(frame, (0, 0), (w, 100), (0, 0, 0), -1)
            
            # Display current prediction
            if self.current_index == -1:
                # Ready state
                main_text = "🎮 MANUAL MODE"
                sub_text = "Press 'N' to start"
                text_color = (100, 200, 255)  # Blue
            else:
                # Showing prediction
                main_text = f"Letter: {current_letter}"
                sub_text = f"Confidence: {current_conf:.1%}"
                text_color = (0, 255, 0)  # Green
            
            # Main display
            cv2.putText(frame, main_text, (20, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, text_color, 3)
            cv2.putText(frame, sub_text, (20, 75),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            
            # Controls info
            controls = [
                f"Total predictions: {self.total_made}",
                "MANUAL CONTROLS:",
                "N = Next prediction",
                "R = Reset | Q = Quit"
            ]
            
            for i, control in enumerate(controls):
                y_pos = h - 80 + (i * 18)
                color = (200, 200, 200) if i > 0 else (0, 255, 255)
                cv2.putText(frame, control, (20, y_pos),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            
            # Show confidence bar (only when predicting)
            if self.current_index >= 0:
                bar_w = 200
                bar_h = 10
                bar_x = w - bar_w - 20
                bar_y = 20
                
                # Background bar
                cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (50, 50, 50), -1)
                # Confidence bar
                fill_w = int(bar_w * current_conf)
                cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), (0, 255, 0), -1)
            
            cv2.imshow('Manual ASL Demo - NO AUTOMATION', frame)
            
            # Handle ONLY manual key presses
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('n'):
                # MANUAL next prediction
                self.manual_next()
                
            elif key == ord('r'):
                # MANUAL reset
                self.reset_predictions()
                
            elif key == ord('q'):
                # Quit
                break
        
        cap.release()
        cv2.destroyAllWindows()
        
        print(f"\n✅ Manual demo finished!")
        print(f"📊 You made {self.total_made} manual predictions")
        print("🎮 Everything was manual control!")

# Run completely manual demo
if __name__ == "__main__":
    print("🎮 COMPLETELY MANUAL ASL PREDICTOR")
    print("⚠️  NO AUTOMATION - ONLY MANUAL CONTROL!")
    print("=" * 50)
    
    demo = CompletelyManualASL()
    demo.run_manual_demo()
