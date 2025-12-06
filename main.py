from Chatbot.QwenChatBot import QwenChatbot
from agent import QwenChatModel

def main():
    model = QwenChatbot(
        model_name="Qwen/Qwen2.5-0.5B-Instruct", 
        device="CPU", 
        use_int8=True
        )
    

    llm = QwenChatModel(chatbot=model)

    print("Type 'exit', 'quit', or 'bye' to stop.\n")
    response = llm.ask("Hello, who are you?")

    try:
        while True:
            user_input = input("You: ")
            if user_input.lower() in ["exit", "quit", "bye"]:
                print("Goodbye!")
                break

            response = llm.ask(user_input)
            # print(f"AI: {response}\n")

    except KeyboardInterrupt:
        print("\nChat terminated manually.")

if __name__ == "__main__":
    main()
