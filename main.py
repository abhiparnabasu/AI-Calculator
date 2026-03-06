from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langgraph.prebuilt import create_react_agent
from dotenv import load_dotenv
from langchain_groq.chat_models import ChatGroq

load_dotenv()

@tool
def calculator(a: float, b: float) -> str:
    """Useful for performing basic arithmetic calculations (addition) with two numbers."""
    print(f"\n[System: Tool 'calculator' called with a={a}, b={b}]")
    return f"The sum of {a} and {b} is {a + b}"

def main():
    # model = ChatOpenAI(model="gpt-4o", temperature=0)
    model = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
    tools = [calculator] 
    
    # create_react_agent returns a compiled graph
    agent = create_react_agent(model, tools)

    print("Welcome! I'm your AI assistant. Type 'quit' to exit.")
    print("You can ask me to perform calculations or chat with me.")

    while True:
        user_input = input("\nYou: ").strip()

        if user_input.lower() == "quit":
            break
        
        if not user_input:
            continue

        print("\nAssistant: ", end="", flush=True)
        
        for chunk in agent.stream(
            {"messages": [HumanMessage(content=user_input)]}
        ):
            if "agent" in chunk:
                for message in chunk["agent"]["messages"]:
                    if message.content:
                        print(message.content, end="", flush=True)
            
            elif "tools" in chunk:
                for message in chunk["tools"]["messages"]:
                    # Optional: Print tool results if you want to see them in the console
                    # print(f"\n[Tool Result: {message.content}]")
                    pass
        print()

if __name__ == "__main__":
    main()
