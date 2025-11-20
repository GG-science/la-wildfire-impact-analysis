"""
Fetch all data from EPA, NOAA, and CalFire APIs
"""

import os
import sys
import subprocess

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import *

def main():
    """Fetch data from all sources"""
    print("=" * 60)
    print("Fetching Data from All Sources")
    print("=" * 60)
    
    scripts = [
        'fetch_epa_data.py',
        'fetch_noaa_data.py',
        'fetch_calfire_data.py'
    ]
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    for script in scripts:
        script_path = os.path.join(script_dir, script)
        print(f"\n{'='*60}")
        print(f"Running {script}...")
        print('='*60)
        
        try:
            result = subprocess.run(
                [sys.executable, script_path],
                cwd=os.path.dirname(script_dir),
                check=True
            )
        except subprocess.CalledProcessError as e:
            print(f"Error running {script}: {e}")
            continue
    
    print("\n" + "=" * 60)
    print("Data fetching complete!")
    print("=" * 60)

if __name__ == "__main__":
    main()

