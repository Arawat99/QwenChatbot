from QwenChatBot import QwenChatbot

def main():
    bot = QwenChatbot(model_name="Qwen/Qwen2.5-0.5B-Instruct", device="AUTO", cache_dir="./Model/Qwen")
    print("Type 'exit', 'quit', or 'bye' to stop.\n")
    response = bot.generate_response("Hello, who are you?")

    try:
        while True:
            user_input = input("You: ")
            if user_input.lower() in ["exit", "quit", "bye"]:
                print("Goodbye!")
                break

            response = bot.generate_response(user_input)
            # print(f"AI: {response}\n")

    except KeyboardInterrupt:
        print("\nChat terminated manually.")

if __name__ == "__main__":
    main()
