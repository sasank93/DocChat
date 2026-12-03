"""A simple rule-based chatbot built with NLTK.

Run:  python chatbot.py
Quit: type "quit" or press Ctrl+C
"""

from nltk.chat.util import Chat, reflections

# Each entry is (regex pattern, [possible responses]).
# %1, %2, ... insert text captured by the (.*) groups in the pattern.
# `reflections` flips pronouns automatically: "I am" -> "you are", "my" -> "your".
pairs = [
    [
        r"hi|hello|hey",
        ["Hello! How can I help you today?", "Hey there! What's on your mind?"],
    ],
    [
        r"my name is (.*)",
        ["Nice to meet you, %1! How can I help?"],
    ],
    [
        r"what is your name\??|who are you\??",
        ["I'm a chatbot built with Python and NLTK."],
    ],
    [
        r"how are you\??",
        ["I'm doing great, thanks for asking! How about you?"],
    ],
    [
        r"i am (.*)|i'm (.*)",
        ["Why do you say you are %1?", "How long have you been %1?"],
    ],
    [
        r"i feel (.*)",
        ["Why do you feel %1?", "Do you often feel %1?"],
    ],
    [
        r"(.*) (help|assist)(.*)",
        ["I can chat about general topics. Try telling me how you feel or ask me a question."],
    ],
    [
        r"what can you do\??",
        ["I can have a simple conversation using pattern matching. Say hi and see!"],
    ],
    [
        r"(.*) weather (.*)",
        ["I can't check live weather, but a weather app or website will give you a forecast."],
    ],
    [
        r"(.*) (thanks|thank you)(.*)",
        ["You're welcome!", "Happy to help!"],
    ],
    [
        r"quit|bye|goodbye|exit",
        ["Goodbye! Have a great day."],
    ],
    # Catch-all: must be last
    [
        r"(.*)",
        ["Interesting. Tell me more.", "I'm not sure I understand. Could you rephrase?"],
    ],
]


def main() -> None:
    chatbot = Chat(pairs, reflections)
    print("Chatbot: Hi! Type 'quit' to exit.")
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nChatbot: Goodbye!")
            break
        if not user_input:
            continue
        print("Chatbot:", chatbot.respond(user_input))
        if user_input.lower() in {"quit", "bye", "goodbye", "exit"}:
            break


if __name__ == "__main__":
    main()
