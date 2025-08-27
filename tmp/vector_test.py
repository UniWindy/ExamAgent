import os

import faiss
from PyPDF2 import PdfReader
from langchain_community.docstore import InMemoryDocstore
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

embeddings = DashScopeEmbeddings(
    model="text-embedding-v4", dashscope_api_key="sk-6928260a04e543779a7e9c6aaab11f5b"
)
index = faiss.IndexFlatL2(len(embeddings.embed_query("hello world")))

vector_store = FAISS(
    embedding_function=embeddings,
    index=index,
    docstore=InMemoryDocstore(),
    index_to_docstore_id={}
)


def extract_text_from_pdf(pdf_path):
    texts = ""
    try:
        reader = PdfReader(pdf_path)
        for page in reader.pages:
            texts += page.extract_text() or ""
    except Exception as e:
        print(f"读取文件 {pdf_path} 出错: {e}")
    return texts


def process_files(directory):
    for filename in os.listdir(directory):
        if filename.lower().endswith(".pdf"):
            full_path = os.path.join(directory, filename)
            print(f"正在处理文件: {full_path}")
            texts = extract_text_from_pdf(full_path)
            chunks = get_pdf_chunks(texts)
            store(chunks, filename)

    vector_store.save_local("faiss_db")


def get_pdf_chunks(pdf_content):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    return text_splitter.split_text(pdf_content)


def store(text_chunks, file_name):
    documents = []
    for chunk in text_chunks:
        document = Document(page_content=chunk, metadata={"source": file_name})
        documents.append(document)
    vector_store.add_documents(documents=documents)


def test_faiss_search(query_text):
    # 加载本地FAISS库
    vector_store = FAISS.load_local("../faiss_db", embeddings, allow_dangerous_deserialization=True)

    # 进行相似度搜索，返回最相近的3条文本
    results = vector_store.similarity_search(query_text, k=3)

    print(f"查询: {query_text}")
    print("最相似的文本片段:")
    for i, doc in enumerate(results, 1):
        print(f"--- 片段 {i} ---")
        print(f"* {doc.page_content} [{doc.metadata}]")
        print()


if __name__ == "__main__":
    # directory = "C:/Users/nsj/Desktop/pdf"  # 替换成你的目录路径
    # process_files(directory)

    test_faiss_search("A的精确度是多少")
