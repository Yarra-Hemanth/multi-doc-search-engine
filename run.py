"""
Main entry point for the application.
Run this file to start the Flask API server.
"""
from src.api import app

if __name__ == '__main__':
    print("=" * 60)
    print("Starting Document Search Engine API")
    print("=" * 60)
    print("\nAPI Endpoints:")
    print("  - Web Interface: http://localhost:5000/")
    print("  - Search API: http://localhost:5000/search")
    print("  - Stats: http://localhost:5000/stats")
    print("  - Health: http://localhost:5000/health")
    print("\n" + "=" * 60)
    
    app.run(debug=True, host='0.0.0.0', port=5000)