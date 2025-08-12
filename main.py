import os
from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate
from langchain_community.document_loaders import PyPDFLoader
import httpx  # CONFIG PROXY

from fastapi import FastAPI
from dotenv import load_dotenv

from model import InputData

load_dotenv()
app = FastAPI()

api_key = os.getenv("api_key")
os.environ['GROQ_API_KEY'] = api_key
chat = ChatGroq(
    model="llama-3.1-8b-instant",
    http_client=httpx.Client(proxy="http://127.0.0.1:8080")  # CONFIG PROXY
)

@app.post("/")
def read_pdf(dados:InputData):
    path = "./data/Politicas_empresa.pdf"
    loader = PyPDFLoader(path)
    lista_documentos = loader.load()

    documento = ''
    for doc in lista_documentos:
        documento  = documento + doc.page_content

    template = ChatPromptTemplate.from_messages([
        # ("system","Você é um assistente virtual empresarial e deve tirar duvidas dos colaboradores em relação a esses documentos. Informe o paragrafo que voce se refrenciar: {informacoes}"),
        ("system","Crie questões com base neste arquivo, questões de alternativa e dissertativa. Forneca em baixo delas suas respostas."),
        # ('user','{input}')
    ])

    chain = template | chat
    response = chain.invoke({'informacoes':documento})
    print(response.content)
    return response.content

