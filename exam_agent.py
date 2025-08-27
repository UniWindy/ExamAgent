import json
import os
from http import HTTPStatus
from typing import Annotated, TypedDict

import dashscope
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.vectorstores import FAISS
from langgraph.constants import END, START
from langgraph.graph import StateGraph, add_messages
from openai import OpenAI

from es_interface import connect_es, get_document_by_filename_and_page, search_exact_string
from prompts import multiple_choice_prompt, yes_no_prompt, \
    general_prompt, image_describe_prompt, key_words_prompt

# 加载环境变量
root_path = "E:/AI//ExamAgent/"
load_dotenv(override=True)
llm_model = init_chat_model("deepseek-chat", model_provider="deepseek")
embeddings = DashScopeEmbeddings(
    model="text-embedding-v4", dashscope_api_key="sk-6928260a04e543779a7e9c6aaab11f5b"
)

vector_store = FAISS.load_local(
    root_path + "faiss_db", embeddings, allow_dangerous_deserialization=True
)
# 向量召回数量
retrieve_k = 10
# 重排序后保留文本数量
rerank_k = 6


class MessagesState(TypedDict):
    messages: Annotated[list, add_messages]
    text_input: str
    image_input: str
    question_type: int  # 1: 选择题 2: 判断题 3: 其他
    key_words: list     # 关键词


def process_image_with_vlm(image_base64: str) -> str:
    """使用VLM模型处理图片，返回文字描述"""
    try:
        # 解码base64图片
        if image_base64.startswith("data:image"):
            image_base64 = image_base64.split(",")[1]

        # 使用通义千问VL模型
        client = OpenAI(
            api_key=os.getenv("DASHSCOPE_API_KEY"),
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        )
        completion = client.chat.completions.create(
            model="qwen-vl-plus",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{image_base64}"
                            },
                        },
                        {
                            "type": "text",
                            "text": image_describe_prompt,
                        },
                    ],
                }
            ],
        )
        print(f"题目识别结果：\n{completion.choices[0].message.content}")
        return completion.choices[0].message.content

    except Exception as e:
        return f"图片处理失败：{str(e)}"


def preprocessing(state: MessagesState):
    """
    数据预处理：题型判断、关键词提取
    """
    image_base64 = state["image_input"]
    if image_base64:
        state["text_input"] += process_image_with_vlm(image_base64)
    if "选择题" in state["text_input"]:
        state["question_type"] = 1
    elif "判断题" in state["text_input"]:
        state["question_type"] = 2
    else:
        state["question_type"] = 3

    prompt = key_words_prompt.format(question=state["text_input"])
    response = llm_model.invoke([{"role": "user", "content": prompt}])
    state["key_words"] = response.content.split(",")
    print(f"关键词：{state['key_words']}")

    state["messages"] = [{"role": "user", "content": state["text_input"]}]
    return state


def my_retriever(state: MessagesState):
    """召回文本"""
    query = state["messages"][0].content
    # 向量检索
    docs = vector_store.search(query=query, search_type="similarity", kwargs={"k": retrieve_k})
    texts = []
    included = set()
    es = connect_es()
    for doc in docs:
        file_name = doc.metadata["file_name"]
        page_num = doc.metadata["page"]
        key = (file_name, page_num)
        if key not in included:
            included.add(key)
            # 通过json获得原文
            with open(f"scratch/{file_name}_chunked.json", 'r', encoding='utf-8') as file:
                updated_report = json.load(file)
                text = f"文件名：{file_name}\n页码：{page_num}\n内容：" + updated_report["content"]["pages"][page_num - 1][
                    "text"]
                texts.append(text)

            # 通过es获得原文
            doc = get_document_by_filename_and_page(es, "rag", file_name, page_num)
            if doc:
                text = f"文件名：{file_name}\n页码：{page_num}\n内容：" + doc["content"]
                texts.append(text)
                print(f"文件名：{file_name}\n页码：{page_num}\n")

    # 关键词匹配
    es = connect_es()
    for key_word in state["key_words"]:
        result = search_exact_string(es, "rag", "content", key_word)
        for hit in result:
            file_name = hit["_source"]["filename"]
            page_num = hit["_source"]["page"]
            doc = get_document_by_filename_and_page(es, "rag", file_name, page_num)
            if doc:
                text = f"文件名：{file_name}\n页码：{page_num}\n内容：" + doc["content"]
                texts.append(text)
                print(f"文件名：{file_name}\n页码：{page_num}\n")



    return {"messages": [{"role": "ai", "content": texts}]}


def rerank(state: MessagesState):
    # pprint.pprint(state)
    query = state["messages"][0].content
    pages = state["messages"][-1].content
    resp = dashscope.TextReRank.call(
        model="gte-rerank-v2",
        query=query,
        documents=pages,
        top_n=rerank_k,
        return_documents=True
    )
    if resp.status_code == HTTPStatus.OK:
        texts = []
        for result in resp["output"]["results"]:
            texts.append(result["document"]["text"])
        return {"messages": [{"role": "ai", "content": texts}]}
    else:
        print("Error:", resp["code"], resp["message"])
        return None


def generate_answer(state: MessagesState):
    """生成回答"""
    question = state["messages"][0].content
    context = state["messages"][-1].content
    prompt = ""
    if state["question_type"] == 1:
        print("生成选择题prompt")
        prompt = multiple_choice_prompt.format(question=question, context=context)
    elif state["question_type"] == 2:
        print("生成判断题prompt")
        prompt = yes_no_prompt.format(question=question, context=context)
    else:
        print("生成其他题prompt")
        prompt = general_prompt.format(question=question, context=context)
    response = llm_model.invoke([{"role": "user", "content": prompt}])
    return {"messages": [response]}


def create_graph():
    workflow = StateGraph(MessagesState)

    workflow.add_node(preprocessing)
    workflow.add_node(my_retriever)
    workflow.add_node(rerank)
    workflow.add_node(generate_answer)

    workflow.add_edge(START, "preprocessing")
    workflow.add_edge("preprocessing", "my_retriever")
    workflow.add_edge("my_retriever", "rerank")
    workflow.add_edge("rerank", "generate_answer")
    workflow.add_edge("generate_answer", END)

    graph = workflow.compile()
    return graph


if __name__ == "__main__":
    graph = create_graph()
    input = {"messages": [{"role": "user", "content": "介绍一下mcp和rag的区别"}]}
    # try:
    #     result = graph.invoke(input)
    #     print(result["messages"][-1].content)
    # except Exception as e:
    #     print(e)
    # for chunk in graph.stream(input):
    #     for node, update in chunk.items():
    #         print("Update from node", node)
    #         pprint.pprint(update["messages"][-1])
    #         print("\n\n")

    for chunk, metadata in graph.stream(input, stream_mode="messages"):
        print(chunk.content, end="")
