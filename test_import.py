"""Test script to check if agents.py can be imported without errors"""
try:
    from agents import create_agent_system
    import os
    from dotenv import load_dotenv
    
    load_dotenv()
    api_key = os.getenv("ANTHROPIC_API_KEY")
    
    if api_key:
        print("✓ API key loaded")
        print("✓ Attempting to create agent system...")
        agent_system = create_agent_system(api_key)
        print("✓ Agent system created successfully!")
    else:
        print("✗ API key not found")
        
except Exception as e:
    import traceback
    print(f"✗ Error: {e}")
    print("\nFull traceback:")
    traceback.print_exc()
