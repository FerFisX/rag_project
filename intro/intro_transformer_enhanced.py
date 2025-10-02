from transformers import pipeline, AutoTokenizer , AutoModelForCausalLM

def create_simple_llm():
    #Iniziatlize the model and tokenizer
    model_name = 'distilgpt2' # using DistilGPT-2 (smaller version of chatgpt)

    # Create the generator pipeline
    generator = pipeline('text-generation',
                         model=model_name,
                         pad_token_id = 50256,
                         truncation=True)

    return generator

def generate_text(generator, prompt, max_length=1000):
    #Generate text

    result = generator(prompt, max_length=max_length, num_return_sequences=1,
                       do_sample=True, temperature=0.7)

    return result[0]["generated_text"]

def run_llm_demo():
    """
    Demostrates basic LLM functionality with explanations
    """
    print("xd Loading Simple LLM Model...")
    generator = create_simple_llm()

    print("\n Simple LLM Demo")
    print("\n This demo shows basic text generation using a small language model")

    #example prompts to demonstrate different capabilities
    prompts = [
        "Once upon a time",
        "In a distant future",
        "The quick brown fox jumps over the lazy dog",
        "What is the capital of France?",
        "Tell me a joke"
    ]

    for prompt in prompts:
        print(f"Prompt:",prompt)
        print("Generated: ",generate_text(generator,prompt))
        input("\n  Press Enter to see next example...")


def interactive_demo():
    """
    Allows users to interact with the model
    """
    print("xd Loading Simple LLM Model...")
    print("Type your prompts (or 'quit' to exit)")
    generator = create_simple_llm()

    while True:
        prompt = input("\n Enter your prompt:")
        if prompt.lower() == 'quit':
            break

        response = generate_text(generator, prompt)
        print(f"Response: {response}\n")

def explain_process():
    """
    Explains the LLM process with a simple example
    """
    print("\n How it works:")
    print("1. Input text -> Tokenization -> Numbers")
    print("2. Numbers -> Model Processing -> Prediction")
    print("3. Prediction -> New Token -> Output Text")

    # Simple tokenization example
    tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
    text = "Hello world!"
    tokens = tokenizer.encode(text)
    decoded = tokenizer.decode(tokens)

    print("\n Example Tokenizations:")
    print(f"Original text: '{text}'")
    print(f"As tokens (numbers): '{tokens}'")
    print(f"Decoded back: '{decoded}'")


if __name__ == "__main__":
    print("Choose a dema:")
    print("1. Run basic demostration")
    print("2. Interactive mode")
    print("3. Explain process")

    choice = input("Enter your choice (1-3): ")
    if choice == "1":
        run_llm_demo()
    elif choice == "2":
        interactive_demo()
    elif choice == "3":
        explain_process()
    else:
        print("Invalid choice")