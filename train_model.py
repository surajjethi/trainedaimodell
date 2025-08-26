import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pickle
import matplotlib.pyplot as plt
from data_loader import ASLDataLoader

# Suppress TensorFlow warnings
tf.get_logger().setLevel('ERROR')

class SimpleASLTrainer:
    def __init__(self):
        self.model = None
        self.history = None
        self.classes = None
        
    def create_model(self, num_classes):
        """Create a simple CNN model for quick training"""
        print("🧠 Creating AI model...")
        
        model = keras.Sequential([
            # Simple but effective architecture
            keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(64, 64, 3)),
            keras.layers.MaxPooling2D(2, 2),
            
            keras.layers.Conv2D(64, (3, 3), activation='relu'),
            keras.layers.MaxPooling2D(2, 2),
            
            keras.layers.Flatten(),
            keras.layers.Dropout(0.5),
            keras.layers.Dense(128, activation='relu'),
            keras.layers.Dense(num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train_quick_model(self, limit_per_class=30):
        """Train model with limited data for speed"""
        print("📊 Loading training data...")
        
        # Load data
        loader = ASLDataLoader()
        
        if loader.train_path is None:
            print("❌ Cannot load dataset. Please fix dataset structure first.")
            return 0.0
        
        X, y = loader.load_sample_data(limit_per_class=limit_per_class)
        
        if len(X) == 0:
            print("❌ No data loaded! Please check dataset structure.")
            return 0.0
        
        self.classes = loader.classes[:len(set(y))]  # Only classes that were loaded
        
        print(f"✅ Loaded {len(X)} images for {len(self.classes)} classes")
        
        # Normalize data
        X = X.astype('float32') / 255.0
        
        # Check if we have enough data for train/test split
        if len(X) < 10:
            print("⚠️  Very small dataset. Using all data for training (no validation).")
            X_train, X_val = X, X
            y_train, y_val = y, y
        else:
            # Split data - ensure we have at least 1 sample per class in each split
            try:
                X_train, X_val, y_train, y_val = train_test_split(
                    X, y, test_size=0.2, random_state=42, stratify=y
                )
            except ValueError:
                # If stratify fails, split without stratification
                X_train, X_val, y_train, y_val = train_test_split(
                    X, y, test_size=0.2, random_state=42
                )
        
        print(f"🔄 Training: {X_train.shape[0]}, Validation: {X_val.shape[0]}")
        
        # Create model
        self.model = self.create_model(len(self.classes))
        
        print("📈 Starting training... (This will take 2-3 minutes)")
        
        # Train model
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=3,  # Very quick training
            batch_size=16,  # Smaller batch for small dataset
            verbose=1
        )
        
        # Evaluate
        val_loss, val_acc = self.model.evaluate(X_val, y_val, verbose=0)
        print(f"🎯 Validation Accuracy: {val_acc:.3f} ({val_acc*100:.1f}%)")
        
        return val_acc
    
    def save_model(self, model_path='asl_model.h5', classes_path='classes.pkl'):
        """Save trained model and classes"""
        print("💾 Saving model...")
        
        self.model.save(model_path)
        
        with open(classes_path, 'wb') as f:
            pickle.dump(self.classes, f)
        
        print(f"✅ Model saved: {model_path}")
        print(f"✅ Classes saved: {classes_path}")

# Main training execution
if __name__ == "__main__":
    print("🤖 ASL Model Training Started!")
    print("=" * 50)
    
    # Create trainer
    trainer = SimpleASLTrainer()
    
    # Train model with small dataset for quick results
    accuracy = trainer.train_quick_model(limit_per_class=20)  # Very small for testing
    
    # Save model if any data was processed
    if accuracy > 0:
        trainer.save_model()
        print(f"🎉 Training completed! Accuracy: {accuracy*100:.1f}%")
        
        if accuracy < 0.3:
            print("💡 Low accuracy is normal with small dataset - good for demo!")
    else:
        print("❌ Training failed. Please check dataset structure.")
    
    print("=" * 50)
    print("✅ Process Complete!")

