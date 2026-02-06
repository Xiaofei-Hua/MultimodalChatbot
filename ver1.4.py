from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_community.chat_message_histories import SQLChatMessageHistory
from langchain_core.runnables import RunnableWithMessageHistory, RunnablePassthrough

from models import llm 

import gradio as gr

from env_utils import OPENAI_API_KEY, OPENAI_BASE_URL
from openai import OpenAI

# 1 提示词模板
prompt = ChatPromptTemplate.from_messages([
    ('system', '{system_message}'),
    MessagesPlaceholder(variable_name='chat_history', optional=True),
    # ('placeholder', '{chat_history}'), 
    ('human', '{input}')
])

chain = prompt | llm # 基础执行链

# 2 存储聊天记录（内存、关系型数据库或者radis数据库）

def get_session_history(session_id: str):
    '''从关系型数据库中的历史消息列表中，返回当前会话的历史聊天消息'''
    return SQLChatMessageHistory(
        session_id=session_id,
        connection='sqlite:///chat_history.db',
    )

# 3 创建带历史记录功能的处理链

chain_with_message_history = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key='input',
    history_messages_key='_db_history'
)

# 4 剪辑和摘要上下文、历史记录：保留最近的前2条消息，把之前的所有需求形成摘要

def summarize_messages(current_input):
    '''剪辑和摘要上下文、历史记录'''
    session_id = current_input['config']['configurable']['session_id']
    if not session_id:
        raise ValueError('必须通过config参数提供session_id')

    # 获取当前会话ID的所有聊天记录
    chat_history = get_session_history(session_id)
    stored_messages = chat_history.messages

    for i, m in enumerate(stored_messages):
        print(i, type(m), getattr(m, "type", None), m)

    if len(stored_messages) <= 2:
        return {
            'original_messages': stored_messages,
            'summary': None
        }

    # 剪辑消息列表
    last_two_messages = stored_messages[-2:]
    messages_to_summarize = stored_messages[:-2]

    summerization_prompt = ChatPromptTemplate.from_messages([
        ('system', '请将以下对话历史压缩为一条保留关键信息的摘要消息'),
        MessagesPlaceholder(variable_name='chat_history'),
        ('human', '请生成包含上述对话核心内容的摘要，保留重要事实和决策'),
    ])

    summerization_chain = summerization_prompt | llm
    # 生成摘要
    summary_message = summerization_chain.invoke({'chat_history': messages_to_summarize})

    return {
       'original_messages': last_two_messages,
       'summary': summary_message
   }

# 最终的链
# RunnablePassthrough 默认会将输入数据原样传递到下游，而.assign()方法允许在保留原始输入的同时，通过指定键值对向输入字典中添加新字段
final_chain = (RunnablePassthrough.assign(messages_summarized=summarize_messages) 
               | RunnablePassthrough.assign(
        input=lambda x: x['input'],
        chat_history=lambda x: x['messages_summarized']['original_messages'],
        system_message=lambda x: f"你是一个乐于助人的助手。尽你所能回答所有问题。摘要：{(x['messages_summarized']['summary'].content)}" if x['messages_summarized'].get('summary') else '无摘要'
    ) | chain_with_message_history)

# res0 = final_chain.invoke(
#     {
#         'input': "你好，我是蔡锷",
#         'config': {'configurable': {'session_id': 'user'}}
#     },
#     config={'configurable': {'session_id': 'user'}}
# )
# print(res0)

# res1 = final_chain.invoke(
#     {
#         'input': "我是谁", 
#         'config': {'configurable': {'session_id': 'user'}}
#     }, 
#     config={'configurable': {'session_id': 'user'}})
# print(res1)

# 开发一个聊天机器人的Web界面

# 旧版gradio写法，已被弃用
# with gr.Blocks(title='多模态聊天机器人', theme=gr.themes.Soft()) as block:
#     chatbot = gr.Chatbot(type='messages', height=500, label='聊天机器人')

# if __name__ == '__main__':
#     block.launch()


# web界面中的核心函数
def add_message(chat_history, user_message):
    if user_message:
        chat_history.append(
            {
                'role': 'user',
                'content': user_message,
            }
        )
    return chat_history, ''


def execute_chain(chat_history):
    input = chat_history[-1]
    res = final_chain.invoke(
        {
            'input': input['content'], 
            'config': {'configurable': {'session_id': 'user'}}
        }, 
        config={'configurable': {'session_id': 'user'}}
    )
    chat_history.append(
        {
            'role': 'assistant',
            'content': res.content,
        }
    )
    return chat_history

def read_audio(audio_message):
    print(audio_message)
    if audio_message is None:
        return ''
    
    client = OpenAI(
        base_url=OPENAI_BASE_URL,
        api_key=OPENAI_API_KEY
    )
    with open(audio_message, 'rb') as audio_file:
        response = client.audio.transcriptions.create(
            model="whisper-1",
            file=audio_file,
            response_format="text"
        )
        return response
            


# 新版
with gr.Blocks(title='多模态聊天机器人') as block:
    # 聊天历史记录的组件
    chatbot = gr.Chatbot(height=500, label='聊天机器人')
    
    with gr.Row():
        # 文字输入的区域
        with gr.Column(scale=4):
            user_input = gr.Textbox(placeholder='请给机器人发送消息...', label='文字输入', max_lines=5)
            submit_btn = gr.Button('发送', variant='primary')

        with gr.Column(scale=1):
            audio_input = gr.Audio(sources=['microphone'], label='语音输入', type='filepath', format='wav')

    # 文本框提交的事件
    chat_msg = user_input.submit(add_message, inputs=[chatbot, user_input], outputs=[chatbot, user_input])
    chat_msg.then(execute_chain, inputs=[chatbot], outputs=[chatbot])

    # 语音输入框的改变事件
    audio_input.change(read_audio, inputs=[audio_input], outputs=[user_input])

    # 按钮点击的事件
    submit_btn.click(add_message, inputs=[chatbot, user_input], outputs=[chatbot, user_input]).then(execute_chain, inputs=[chatbot], outputs=[chatbot])


if __name__ == '__main__':
    block.launch(
        theme=gr.themes.Soft(),
        server_port=7833,
    )