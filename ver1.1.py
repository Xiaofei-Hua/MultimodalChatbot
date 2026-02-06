from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_community.chat_message_histories import SQLChatMessageHistory
from langchain_core.runnables import RunnableWithMessageHistory

from models import llm 

# 1 提示词模板
prompt = ChatPromptTemplate.from_messages([
    ('system', '你是一个乐于助人的助手。尽你所能回答所有问题，提供的聊天历史包含与你对话用户的相关信息'),
    MessagesPlaceholder(variable_name='chat_history', optional='True'),
    ('human', '{input}')
])

chain = prompt | llm # 基础执行链

# 2 存储聊天记录 （内存、关系型数据库或者radis数据库）

def get_session_history(session_id: str):
    '''从关系型数据库中的历史消息列表中，返回当前会话的历史聊天消息'''
    return SQLChatMessageHistory(
        session_id=session_id,
        connection_string='sqlite:///chat_history.db',
    )

# 3 创建带历史记录功能的处理链

chain_with_message_history = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_message_key='input',
    history_message_key='chat_history'
)

res0 = chain_with_message_history.invoke({'input': "你好，我叫华晓飞"}, config={'configurable': {'session_id': 'admin'}})
print(res0)
res1 = chain_with_message_history.invoke({'input': "我是谁"}, config={'configurable': {'session_id': 'admin'}})
print(res1)