import uuid
import base64
import io
from PIL import Image

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_community.chat_message_histories import SQLChatMessageHistory
from langchain_core.runnables import RunnableWithMessageHistory, RunnablePassthrough

from models import llm, multiModel

import gradio as gr

from env_utils import OPENAI_API_KEY, OPENAI_BASE_URL
from openai import OpenAI


prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "你是一个多模态AI助手，可以处理文本、音频和图像输入"),
        MessagesPlaceholder(variable_name="messages"), # 代表：历史信息
    ]
)

chain = prompt | multiModel

def get_session_history(session_id: str):
    """ 从关系型数据库中的历史消息列表中，返回当前会话的历史聊天消息 """
    return SQLChatMessageHistory(
        session_id=session_id,
        connection="sqlite:///chat_history.db",
    )

chain_history = RunnableWithMessageHistory(
    chain,
    get_session_history,
)

config = {"configurable": {"session_id": str(uuid.uuid4())}}

def get_last_user_after_assistant(history):
    """ 反向遍历找到最后一个assistant的位置，并返回后面的所有user消息 """
    if not history:
        return None
    if history[-1]["role"] == "assistant":
        return None
    
    last_assistant_idx = len(history) - 1
    while last_assistant_idx >= 0:
        if history[last_assistant_idx]["role"] == "assistant":
            break
        else:
            last_assistant_idx -= 1

    return history[last_assistant_idx + 1 : ]
        

def add_messages(history, messages):
    """ 将用户输入的消息添加到聊天记录 """
    if messages.get("files"):
        for msg in messages["files"]:
            history.append({
                "role": "user",
                "content": {"path": msg}
            })

    
    # 处理文本消息
    txt = (messages.get("text") or "").strip()
    if txt:
        history.append({
            "role": "user", 
            "content": txt
        })

    return history, gr.MultimodalTextbox(value=None, interactive=False) # 返回更新后的历史和重置的输入框

def transcribe_audio(audio_path):
    """ 使用Base64处理语音转为 """
    
    # 目前多模态大模型支持两种传参方式：1. base64(字符串，本地) 2. 网络访问的url地址（外网的服务器上）

    try:
        with open(audio_path, "rb") as audio_file:
            audio_data = base64.b64encode(audio_file.read()).decode("utf-8")
        audio_message = { # 把音频文件封装成一条消息
            "type": "audio_url",
            "audio_url": {
                "url": f"data:audio/wav;base64,{audio_data}",
                "duration": 30 # 单位：秒（帮助模型优化处理）
            }
        }
        return audio_message
    except Exception as e:
        print(e)
        return {}
    

def transcribe_image(image_path):

    with Image.open(image_path) as img:
        # 获取原始图片的格式（如JPEG/PNG）
        img_format = img.format if img.format else "JPEG"

        buffered = io.BytesIO()
        img.save(buffered, format=img_format)

        image_data = base64.b64encode(buffered.getvalue()).decode("utf-8")
        return {
            "type": "image_url",
            "image_url": {
                "url": f"data:image/{image_data.lower()};base64,{image_data}",
                "detail": "low"
            }
        }
    

def iter_parts(content):
    if content is None:
        return []
    return content if isinstance(content, list) else [content]

def extract_text_or_path(part):
    if isinstance(part, dict) and "type" in part:
        if part["type"] == "text":
            return ("text", part.get("text", ""))
        if part["type"] == "file":
            file_obj = part.get("file") or {}
            return ("file", file_obj.get("path"))

    if isinstance(part, str):
        return ("text", part)
    if isinstance(part, dict) and "path" in part:
        return ("file", part["path"])

    return (None, None)


def submit_messages(history):
    """ 提交用户输入的消息，生成机器人回复 """ 

    user_messages = get_last_user_after_assistant(history)
    
    content = []
    print(user_messages)

    for msg in (user_messages or []):
        for part in iter_parts(msg.get("content")):
            kind, val = extract_text_or_path(part)
            if kind == "text":
                if val.strip():
                    content.append({
                        "type": "text", 
                        "text": val
                    })
            elif kind == "file":
                if not val:
                    continue
                file_path = val
                if file_path.endswith(".wav"):
                    content.append(transcribe_audio(file_path))
                elif file_path.lower().endswith((".jpg",".jpeg",".png")):
                    content.append(transcribe_image(file_path))

    
    input_message = HumanMessage(content=content)
    
    resp = chain_history.invoke(
        {"message": input_message},
        config=config
    )
    history.append({
        "role": "assistant",
        "content": resp.content
    })
    return history

with gr.Blocks(title="多模态聊天机器人") as block:
    # 聊天历史记录的组件
    chatbot = gr.Chatbot(group_consecutive_messages=False, height=500, label="聊天机器人")

    # 创建多模态输入框
    chat_input = gr.MultimodalTextbox(
        interactive=True,
        file_types=["image", ".wav", ".mp4"],
        file_count="multiple", # 运行多文件上传
        placeholder="请输入信息或上传文件...", # 输入框提示文本
        show_label=False, # 不显示标签
        sources=["microphone", "upload"]
    )

    chat_input.submit(
        add_messages,
        inputs=[chatbot, chat_input],
        outputs=[chatbot, chat_input]
    ).then(
        submit_messages, 
        inputs=[chatbot],
        outputs=[chatbot]
    ).then( # 回复完成后重新激活输入框
        lambda: gr.MultimodalTextbox(interactive=True), # 匿名函数重置输入框
        None, # 无输入
        [chat_input], # 输出到输入框
    )

if __name__ == "__main__":
    block.launch(
        theme=gr.themes.Soft(),
        server_port=7887,
    )