import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

class ASLDataLoader:
    def __init__(self):
        # Try different possible paths
        possible_paths = [
            'asl_alphabet_train',
            'asl_alphabet_train/asl_alphabet_train',
            'asl-alphabet',
            'train',
            'data/train'
        ]
        
        self.train_path = None
        
        # Find the correct path
        for path in possible_paths:
            if os.path.exists(path):
                # Check if this path has letter folders (A, B, C, etc.)
                contents = os.listdir(path)
                if any(item in contents for item in ['A', 'B', 'C']):
                    self.train_path = path
                    break
        
        if self.train_path is None:
            print("❌ Dataset not found! Please check folder structure.")
            print("Looking for folders with structure: dataset_folder/A/, dataset_folder/B/, etc.")
            return
            
        print(f"✅ Found dataset at: {self.train_path}")
        
        # Get all class folders
        all_items = os.listdir(self.train_path)
        # Filter only directories that look like ASL classes
        self.classes = []
        for item in sorted(all_items):
            item_path = os.path.join(self.train_path, item)
            if os.path.isdir(item_path):
                # Check if it's a letter or ASL class (not empty)
                if len(os.listdir(item_path)) > 0:
                    self.classes.append(item)
        
        print(f"Found {len(self.classes)} classes: {self.classes[:5]}..." if len(self.classes) > 5 else f"Found classes: {self.classes}")
    
    def check_dataset(self):
        """Quick dataset verification"""
        if self.train_path is None:
            return False
            
        print("🔍 Dataset Verification:")
        print(f"📁 Train folder: {self.train_path}")
        
        total_images = 0
        for class_name in self.classes[:5]:  # Check first 5 only
            class_path = os.path.join(self.train_path, class_name)
            if os.path.exists(class_path):
                files = [f for f in os.listdir(class_path) 
                        if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
                count = len(files)
                total_images += count
                print(f"   {class_name}: {count} images")
        
        print(f"📊 Sample total: {total_images} images")
        return total_images > 0
    
    def load_sample_data(self, limit_per_class=20):
        """Load small sample for quick testing"""
        if self.train_path is None:
            print("❌ No valid dataset path found")
            return np.array([]), np.array([])
            
        X_train, y_train = [], []
        
        print("📥 Loading sample data...")
        
        for i, class_name in enumerate(self.classes):
            class_path = os.path.join(self.train_path, class_name)
            
            if not os.path.exists(class_path):
                print(f"⚠️  Skipping {class_name} - folder not found")
                continue
            
            # Get image files only
            all_files = os.listdir(class_path)
            image_files = [f for f in all_files 
                          if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'))]
            
            # Limit files for quick loading
            selected_files = image_files[:limit_per_class]
            
            loaded_count = 0
            for img_name in selected_files:
                img_path = os.path.join(class_path, img_name)
                
                try:
                    img = cv2.imread(img_path)
                    if img is not None:
                        img = cv2.resize(img, (64, 64))
                        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        X_train.append(img)
                        y_train.append(i)
                        loaded_count += 1
                    else:
                        print(f"⚠️  Could not load: {img_path}")
                except Exception as e:
                    print(f"❌ Error loading {img_path}: {e}")
            
            print(f"✅ {class_name}: Loaded {loaded_count}/{len(selected_files)} images")
            
            # Stop if we have enough classes for demo
            if i >= 9:  # Load first 10 classes only for quick demo
                print("📊 Loaded first 10 classes for quick demo")
                break
        
        if len(X_train) == 0:
            print("❌ No images loaded! Check your dataset structure.")
            return np.array([]), np.array([])
        
        print(f"🎉 Total loaded: {len(X_train)} images for {len(set(y_train))} classes")
        return np.array(X_train), np.array(y_train)

# Auto-detect and test setup
if __name__ == "__main__":
    print("🔍 Auto-detecting ASL dataset...")
    
    loader = ASLDataLoader()
    
    if loader.train_path is None:
        print("\n📋 Manual Check Instructions:")
        print("1. Open your project folder in file explorer")
        print("2. Look for folder containing A, B, C... subfolders")
        print("3. Note the exact path and update data_loader.py")
        print("\nCommon folder structures:")
        print("- asl_alphabet_train/A/, B/, C/...")
        print("- train/A/, B/, C/...")
        print("- data/A/, B/, C/...")
    else:
        # Test data loading
        if loader.check_dataset():
            print("\n🚀 Testing data loading...")
            X, y = loader.load_sample_data(limit_per_class=5)  # Very small test
            
            if len(X) > 0:
                print(f"✅ Success! Loaded {len(X)} images")
                print(f"📊 Image shape: {X[0].shape}")
                print(f"📝 Classes loaded: {len(set(y))}")
                
                # Show sample if matplotlib available
                try:
                    plt.figure(figsize=(10, 2))
                    for i in range(min(5, len(X))):
                        plt.subplot(1, 5, i+1)
                        plt.imshow(X[i])
                        plt.title(f"Class {y[i]}")
                        plt.axis('off')
                    plt.suptitle("Sample Images Loaded")
                    plt.show()
                    print("📸 Sample images displayed!")
                except:
                    print("📸 Images loaded successfully (matplotlib not available for display)")
            else:
                print("❌ No images loaded - check dataset structure")
