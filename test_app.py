#!/usr/bin/env python3
"""
Simple test script for the Cats vs Dogs Classifier web app
"""

import requests
import json
import time
import os

def test_health_endpoint():
    """Test the health endpoint"""
    try:
        response = requests.get('http://localhost:8080/health', timeout=10)
        if response.status_code == 200:
            data = response.json()
            print("✅ Health check passed!")
            print(f"   Status: {data.get('status')}")
            print(f"   Model loaded: {data.get('model_loaded')}")
            return True
        else:
            print(f"❌ Health check failed with status code: {response.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print("❌ Could not connect to the app. Is it running?")
        return False
    except Exception as e:
        print(f"❌ Health check error: {e}")
        return False

def test_home_page():
    """Test the home page loads"""
    try:
        response = requests.get('http://localhost:8080/', timeout=10)
        if response.status_code == 200:
            print("✅ Home page loads successfully!")
            return True
        else:
            print(f"❌ Home page failed with status code: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Home page error: {e}")
        return False

def main():
    print("🧪 Testing Cats vs Dogs Classifier Web App")
    print("=" * 50)
    
    # Test health endpoint
    health_ok = test_health_endpoint()
    
    # Test home page
    home_ok = test_home_page()
    
    print("\n" + "=" * 50)
    if health_ok and home_ok:
        print("🎉 All tests passed! Your app is ready for deployment.")
        print("\n📋 Next steps:")
        print("1. Push your code to GitHub")
        print("2. Deploy using one of the options in DEPLOYMENT.md")
        print("3. Share your public URL with others!")
    else:
        print("❌ Some tests failed. Check the errors above.")
        print("\n💡 Make sure to:")
        print("1. Start the Flask app: python app.py")
        print("2. Check that the model file exists: checkpoints/best_model.keras")

if __name__ == "__main__":
    main()
