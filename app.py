from typing import List

import uvicorn
from dotenv import load_dotenv
from fastapi import HTTPException, FastAPI
from pydantic import BaseModel

from exam_agent import create_graph, MessagesState

load_dotenv(override=True)
app = FastAPI()

# 创建图实例（启动时创建一次）
graph = create_graph()


class ImageContent(BaseModel):
    type: str
    image_url: dict


class TextContent(BaseModel):
    type: str
    text: str


class Message(BaseModel):
    role: str
    content: str | List[dict]


class ChatRequest(BaseModel):
    messages: List[Message]


class ChatResponse(BaseModel):
    messages: List[Message]


def extract_text_from_messages(messages: List[Message]) -> MessagesState:
    """从消息中提取文本内容，包括图片描述"""
    text_input = ""
    image_input = ""

    for message in messages:
        if message.role == "user":
            if isinstance(message.content, str):
                # 纯文本消息
                text_input += message.content + "\n"
            elif isinstance(message.content, list):
                # 多模态消息（文本+图片）
                for content in message.content:
                    if content.get("type") == "text":
                        text_input += content["text"] + "\n"
                    elif content.get("type") == "image_url":
                        # 处理图片
                        image_url = content["image_url"]["url"]
                        if image_url.startswith("data:image"):
                            image_input = image_url

    return text_input, image_input


@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    try:
        # 提取并处理所有消息内容（包括图片）
        text_input, image_input = extract_text_from_messages(request.messages)

        if not text_input.strip() and not image_input.strip():
            raise HTTPException(status_code=400, detail="没有有效的输入内容")

        state = {"text_input": text_input, "image_input": image_input}

        # 运行图，获取结果
        result = graph.invoke(state)

        ai_answer = result["messages"][-1].content

        # 返回结果
        return ChatResponse(messages=[Message(role="assistant", content=ai_answer)])

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8012)
