
from dotenv import load_dotenv
import os
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool
from langgraph.prebuilt import create_react_agent

# Load your .env API key
load_dotenv()

# ✅ Step 1: Create a simple calculator tool
@tool
def calculator(expression: str) -> str:
    """Evaluate a basic math expression (e.g., 2 + 2, 23 * 47)."""
    try:
        result = eval(expression, {"__builtins__": {}}, {})
        return str(result)
    except Exception as e:
        return f"Error: {e}"

# ✅ Step 2: Set up the assistant
def main():
    print("✅ Gemini AI Assistant (Chatbot + Tools). Type 'quit' to exit.\n")

   # Load Gemini model
    model = ChatGoogleGenerativeAI(
        model="gemini-pro-latest",  # Use a valid Gemini model
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=0
    )

    # Tools the agent can use
    tools = [calculator]

    # Create ReAct-style agent (can chat + call tools when needed)
    agent_executor = create_react_agent(model, tools)

    # ✅ Chat loop
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ["quit", "exit"]:
            print("Goodbye! 👋")
            break

        print("Assistant: ", end="", flush=True)
        try:
            for chunk in agent_executor.stream({"messages": [HumanMessage(content=user_input)]}):
                if "agent" in chunk and "messages" in chunk["agent"]:
                    for message in chunk["agent"]["messages"]:
                        print(message.content, end="", flush=True)
            print()
        except Exception as e:
            print(f"\n❌ Error: {e}\n")


if __name__ == "__main__":
    main()
