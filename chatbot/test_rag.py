from rag import get_rag_response


questions = [
    "What did Lexie accomplish at 8bit?",
    "What is Lexie currently developing at 8bit?",
    "Explain Lexie's F1 telemetry dashboard.",
    "How did Lexie build her portfolio chatbot?",
    "What is Lexie's GPA?"
]


for question in questions:
    print("\n" + "=" * 60)
    print("QUESTION:", question)
    print("=" * 60)

    try:
        answer = get_rag_response(question)
        print("\nANSWER:")
        print(answer)

    except Exception as error:
        print("\nERROR:", error)
