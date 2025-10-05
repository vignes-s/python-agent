from dotenv import load_dotenv
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage

# Load environment variables from .env file
load_dotenv()

def main():
    print("Welcome! I'm your Gemini AI assistant. Type 'quit' to exit.\n")

    # Initialize Gemini model
    model = ChatGoogleGenerativeAI(
        model="gemini-pro-latest",
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=0
    )

    while True:
        user_input = input("You: ").strip()

        if user_input.lower() in ["quit", "exit"]:
            print("Goodbye! 👋")
            break

        # Streaming response from Gemini
        print("Assistant: ", end="", flush=True)
        try:
            for chunk in model.stream([HumanMessage(content=user_input)]):
                print(chunk.content, end="", flush=True)
            print()
        except Exception as e:
            print(f"\n❌ Error: {e}\n")


if __name__ == "__main__":
    main()
