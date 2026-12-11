#!/usr/bin/env python
import uvicorn
import sys
sys.path.insert(0, r"C:\Users\nesto\orca\projects\DeepFake Audio Project 3")
from src.inference_api import app

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8081)
