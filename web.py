import json
import os
import base64
from io import BytesIO
from PIL import Image

import gradio as gr
import requests

API_URL = "http://127.0.0.1:8012/chat"  # 根据实际地址修改
os.environ["http_proxy"] = ""
os.environ["https_proxy"] = ""


def encode_image_to_base64(image):
    """将图片转换为base64编码"""
    if image is None:
        return None

    # 如果是PIL Image对象，转换为base64
    if hasattr(image, "save"):
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        img_str = base64.b64encode(buffer.getvalue()).decode()
        return img_str

    return None


def chat_with_agent(user_input, image, history):
    # 构造消息
    messages = []

    # 如果有图片，先添加图片消息
    if image is not None:
        img_base64 = encode_image_to_base64(image)
        if img_base64:
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "请分析这张图片"},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{img_base64}"},
                        },
                    ],
                }
            )

    # 添加文字消息
    if user_input.strip():
        messages.append({"role": "user", "content": user_input})

    if not messages:
        return "", None, history

    payload = {"messages": messages}
    try:
        resp = requests.post(API_URL, data=json.dumps(payload), timeout=60)
        resp.raise_for_status()
        data = resp.json()
        # 取返回的assistant消息
        assistant_msg = data["messages"][-1]["content"]
    except Exception as e:
        assistant_msg = f"Error: {e}"

    # 更新对话历史
    history = history or []
    # 构造显示用的消息
    user_display = ""
    if image is not None:
        user_display += "[图片] "
    if user_input.strip():
        user_display += user_input

    history.append((user_display, assistant_msg))
    return "", None, history


def clear_history():
    """清除对话历史"""
    return []


def send_message(user_input, image, history):
    """发送消息的处理函数"""
    return chat_with_agent(user_input, image, history)


# 自定义CSS
custom_css = """
.container {
    max-width: 1200px;
    margin: 0 auto;
}
.chat-container {
    display: flex;
    flex-direction: column;
    height: 500px;
}
.input-container {
    display: flex;
    gap: 10px;
    align-items: flex-end;
    margin-top: 10px;
}
.text-input {
    flex: 1;
}
.send-btn {
    height: 40px;
    min-width: 80px;
}
.image-preview {
    max-width: 150px;
    max-height: 150px;
    border-radius: 8px;
    border: 2px solid #e0e0e0;
    margin-top: 10px;
}
.paste-hint {
    background: #f0f8ff;
    border: 1px solid #b0d4f1;
    border-radius: 4px;
    padding: 8px;
    margin: 10px 0;
    font-size: 12px;
    color: #2c5aa0;
}
"""


with gr.Blocks(css=custom_css) as demo:
    gr.Markdown("# 🤖 MyTestAgent - 支持图片对话")

    # 添加粘贴提示
    with gr.Row():
        gr.Markdown(
            """
        <div class="paste-hint">
        💡 <strong>粘贴图片方法：</strong><br>
        1. 复制任意图片到剪贴板<br>
        2. 点击下方的"图片上传"区域<br>
        3. 按 Ctrl+V 粘贴图片
        </div>
        """
        )

    with gr.Row():
        with gr.Column(scale=4):
            chatbot = gr.Chatbot(height=400, label="对话历史")

            with gr.Row():
                with gr.Column(scale=4):
                    msg = gr.Textbox(
                        placeholder="请输入你的问题...", lines=2, label="输入框"
                    )
                with gr.Column(scale=1):
                    send_btn = gr.Button("发送", variant="primary", size="sm")
                    clear_btn = gr.Button("清除", variant="secondary", size="sm")

        with gr.Column(scale=1):
            gr.Markdown("### 📷 图片上传")
            image_preview = gr.Image(
                label="点击此处，然后按Ctrl+V粘贴图片",
                height=150,
                interactive=True,
                type="pil",
            )
            gr.Markdown("**💡 提示：** 点击图片区域后按 Ctrl+V 粘贴")

    state = gr.State([])

    # 绑定事件
    send_btn.click(
        send_message,
        inputs=[msg, image_preview, state],
        outputs=[msg, image_preview, chatbot],
    )

    msg.submit(
        send_message,
        inputs=[msg, image_preview, state],
        outputs=[msg, image_preview, chatbot],
    )

    clear_btn.click(clear_history, outputs=[chatbot])

    # 添加说明
    gr.Markdown(
        """
    ### 💡 使用说明
    - 在文本框中输入问题
    - 点击图片上传区域，然后按 Ctrl+V 粘贴图片
    - 支持同时发送图片和文字
    - 点击发送按钮或按回车键提交
    - 图片会自动转换为文字描述后处理
    """
    )

demo.launch(server_name="127.0.0.1", server_port=7260, share=False)
