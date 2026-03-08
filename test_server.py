"""Simple test script to check if the server can start"""
import sys

print("Testing imports...")

try:
    print("1. Testing basic imports...")
    from fastapi import FastAPI
    print("   ✓ FastAPI imported")
    
    print("2. Testing dotenv...")
    from dotenv import load_dotenv
    import os
    load_dotenv()
    print("   ✓ dotenv loaded")
    
    print("3. Testing API key...")
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if api_key:
        print(f"   ✓ API key found (length: {len(api_key)})")
    else:
        print("   ✗ API key not found")
    
    print("4. Testing agents import...")
    try:
        from agents import create_agent_system
        print("   ✓ agents.py imported successfully")
        
        if api_key:
            print("5. Testing agent system creation...")
            agent_system = create_agent_system(api_key)
            print("   ✓ Agent system created successfully")
        else:
            print("   ⚠ Skipping agent system creation (no API key)")
            
    except Exception as e:
        print(f"   ✗ Error importing agents: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    print("\n" + "="*60)
    print("All tests passed! Server should start correctly.")
    print("="*60)
    
except Exception as e:
    print(f"\n✗ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
