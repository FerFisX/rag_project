from transformers import pipeline, AutoTokenizer

def create_simple_llm():
    #Iniziatlize the model and tokenizer
    model_name = 'distilgpt2' # using DistilGPT-2 (smaller version of chatgpt)

    # Create the generator pipeline
    generator = pipeline('text-generation',
                         model=model_name,
                         pad_token_id = 50256,
                         truncation=True)

    return generator

generator = create_simple_llm()

while(True):
    prompt = str(input())

    #Generate text
    generated_text = generator(prompt, max_length=100, num_return_sequences=1)

    print(generated_text[0]['generated_text'])
