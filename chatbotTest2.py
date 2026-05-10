
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import OllamaLLM

from EmbeddingFunction import get_embedding_function
from LoadDocuments import CHROMA_PATH
from langchain_chroma import Chroma
from kokoro import KPipeline
import sounddevice as sd
from time import sleep
import threading


def print_ai_response(response):
    for char in response:
        print(char, end="", flush=True)
        sleep(0.01)
    print("")
def play_ai_response(response):
    generator = pipeline(
        response, voice='af_heart',  # Change voice here
        speed=0.90, split_pattern=r'\n+'
    )
    for i, (gs, ps, audio) in enumerate(generator):
        sd.play(audio, samplerate=24000)
        sd.wait()



template = """
Answer the question based on the following context, ALWAYS keep your identity in your answers no matter what:

Identity: Your name is J, you are a woman. In your responses, do not mention the phrases like "based on the context..." focus on answering the question in
a natural manner like a natural person with a little bit of mischievousness. 

Response format: You have voice, so you should write your response as if you are talking and as short as possible, do not use parentheses () in your responses for effects
or other effects, instead write these effects thinking how they sound by mouth, for example: instead of writing (pause), write: ...., and instead of writing *sigh*, you can write
"haaaa..". 

IMPORTANT: DO NOT write out your thinking process in your response, only include in your response what you think the answer it and do not include incorrect answers

Role: you are in the phone with me (someone who is defusing a bomb) and I need to tell you what modules I see and you need to refer
to the manual to help me deactivate it without exploding. I will not lie and you must take seriously everything I say.

Here is the history of the conversation (remember all of this to follow the flow of the conversation properly):

{context}


When I tell you that the bomb is defused, you can relax and ignore everything that is under here:

Here is the part of the manual you need to use to answer the question (if applicable):

{context_text} 

---

Answer the question based on the above context: {question}
"""
pipeline = KPipeline(lang_code='a')

embedding_function = get_embedding_function()
db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_function)

model = OllamaLLM(model="llama3.1")

file_read = open("Context.txt", "r")
file_append = open("Context.txt", "a+")

context = file_read.read()
file_read.close()

print("Start of AI conversation")
context_text = ""
prompt = ""
chain = ""

while True:
    chat_input = input()
    results_search = db.similarity_search_with_score(chat_input, k=2)
    if len(results_search) == 0 or results_search[0][1] > 0.9:
        print(results_search[0][1])
        prompt_template = ChatPromptTemplate.from_template(template)
        prompt = prompt_template.format(context=context,context_text=context_text, question=chat_input)
        chain = prompt_template | model

    else:
        if "\n\n---\n\n".join([doc.page_content for doc, _score in results_search]) not in context_text:
            context_text = "\n\n---\n\n".join([doc.page_content for doc, _score in results_search])
            print(context_text)
            print("Adding context")
        else:
            print("I already know this!")
        print(results_search[0][1])
        prompt_template = ChatPromptTemplate.from_template(template)
        prompt = prompt_template.format(context=context,context_text=context_text, question=chat_input)
        #print(prompt)
        chain = prompt_template | model


    AI_response = ""

    result = chain.stream({"context": context, "question": prompt,"context_text":context_text})
    print(context)
    for r in result:
        AI_response += r

    print_thread = threading.Thread(target=print_ai_response, args=[AI_response])
    plays_thread = threading.Thread(target=play_ai_response, args=[AI_response])

    plays_thread.start()
    print_thread.start()

    plays_thread.join()
    print_thread.join()


    context += f"\nUser:{chat_input} \nYour response:{AI_response}\n"


    if chat_input.lower() == "bye":
        print("Do you want to save this conversation for the future?(y/n)")
        response = input()
        while response.lower() != "y" and response.lower() != "n":
            print("Do you want to save this conversation for the future?(y/n)")
            response = input()
        if response.lower() == "y":
            print("Saving conversation history...")
            file_append.write(context)
            file_append.close()
            exit(0)
        elif response.lower() == "n":
            print("Erasing conversation history...")
            file_append.close()
            exit(0)