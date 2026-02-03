import requests
import json
import sys

# ==============================================================================
# CONFIGURATION
# ==============================================================================
# NOTE: Replace this IP with your current AWS EC2 Public IP
AWS_SERVER_IP = "YOUR_AWS_PUBLIC_IP"
# Example: AWS_SERVER_IP = "54.123.45.67"

if AWS_SERVER_IP == "YOUR_AWS_PUBLIC_IP":
    print("❌ Error: Please update the AWS_SERVER_IP in chat.py first!")
    sys.exit(1)

API_URL = f"http://{AWS_SERVER_IP}:8000/v1/chat/completions"

def chat_with_model():
    print("\n" + "="*50)
    print("🤖 Qwen2.5-Code Remote Assistant")
    print(f"📡 Connecting to: {API_URL}")
    print("📝 Type 'exit', 'quit', or 'q' to end the chat.")
    print("="*50 + "\n")

    # History ensures the model remembers context (Multi-turn conversation)
    history = [
        {"role": "system", "content": "You are an expert coding assistant. Provide clear, concise, and correct Python code solutions."}
    ]

    while True:
        try:
            user_input = input("👨‍💻 You: ")
            if user_input.lower() in ["exit", "quit", "q"]:
                print("👋 Exiting chat. Goodbye!")
                break
            
            if not user_input.strip():
                continue

            # Add user message to history
            history.append({"role": "user", "content": user_input})
            print("⏳ Thinking...", end="", flush=True)

            payload = {
                "messages": history,
                "model": "qwen-code", # The server ignores this name, uses loaded model
                "temperature": 0.7,
                "max_tokens": 2048,
                "stream": False
            }
            
            try:
                response = requests.post(API_URL, json=payload, timeout=60)
                
                # Clear "Thinking..."
                print("\r" + " " * 20 + "\r", end="", flush=True)

                if response.status_code == 200:
                    result = response.json()
                    ai_content = result['choices'][0]['message']['content']
                    
                    print(f"🤖 AI:\n{ai_content}\n")
                    print("-" * 50)
                    
                    # Add assistant reply to history
                    history.append({"role": "assistant", "content": ai_content})
                else:
                    print(f"\n❌ Server Error ({response.status_code}): {response.text}")

            except requests.exceptions.ConnectionError:
                print("\n❌ Failed to connect. Is the AWS server running?")
                print(f"   Check URL: {API_URL}")
            except requests.exceptions.Timeout:
                print("\n❌ Request timed out. The model might be taking too long.")

        except KeyboardInterrupt:
            print("\n👋 Chat interrupted.")
            break

if __name__ == "__main__":
    chat_with_model()