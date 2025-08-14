#!/usr/bin/env python3
"""
Start script for the Cats vs Dogs Classifier web app
"""

import os
import sys
import subprocess
import time

def check_model_exists():
    """Check if the trained model exists"""
    model_path = 'checkpoints/best_model.keras'
    if not os.path.exists(model_path):
        print("❌ Model file not found!")
        print(f"   Expected: {model_path}")
        print("   Please run the training first: python train.py --use-tfds --epochs 3")
        return False
    print(f"✅ Model found: {model_path}")
    return True

def check_dependencies():
    """Check if required packages are installed"""
    try:
        import flask
        import tensorflow
        import PIL
        print("✅ All dependencies are installed")
        return True
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("   Run: pip install -r requirements.txt")
        return False

def start_app():
    """Start the Flask application"""
    print("🚀 Starting Cats vs Dogs Classifier Web App...")
    print("=" * 50)
    
    # Check prerequisites
    if not check_model_exists():
        return False
    
    if not check_dependencies():
        return False
    
    print("\n🌐 Starting Flask server...")
    print("   Local URL: http://localhost:8080")
    print("   Health check: http://localhost:8080/health")
    print("   Press Ctrl+C to stop the server")
    print("=" * 50)
    
    try:
        # Start the Flask app
        subprocess.run([sys.executable, "app.py"])
    except KeyboardInterrupt:
        print("\n👋 Server stopped by user")
    except Exception as e:
        print(f"❌ Error starting server: {e}")
        return False
    
    return True

if __name__ == "__main__":
    start_app()
