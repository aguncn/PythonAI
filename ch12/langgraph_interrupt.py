from IPython.display import Image, display
from typing_extensions import TypedDict
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt  # ⭐ 核心：动态中断
from langgraph.graph import START, END, StateGraph

class State(TypedDict):
    input: str  # 简单状态：只包含输入字符串

def step_1(state: State) -> State:
    print("---Step 1---")
    return state  # 直接返回状态，不做修改

def step_2(state: State) -> State:
    # 检查输入长度
    if len(state['input']) > 5:
        # 抛出 NodeInterrupt，已不用，使用inerrupt传递中断原因
        raise interrupt(f"Received input that is longer than 5 characters: {state['input']}")

    print("---Step 2---")
    return state

def step_3(state: State) -> State:
    print("---Step 3---")
    return state

builder = StateGraph(State)

# 添加三个节点
builder.add_node("step_1", step_1)
builder.add_node("step_2", step_2)
builder.add_node("step_3", step_3)

# 添加边：定义执行顺序
builder.add_edge(START, "step_1")
builder.add_edge("step_1", "step_2")
builder.add_edge("step_2", "step_3")
builder.add_edge("step_3", END)

# 设置内存检查点（必需！）
memory = MemorySaver()

# 编译图
graph = builder.compile(checkpointer=memory)

initial_input = {"input": "hello kelly"}  #
thread_config = {"configurable": {"thread_id": "1"}}

# 运行图
for event in graph.stream(initial_input, thread_config, stream_mode="values"):
    print(event)

state = graph.get_state(thread_config)
print(state.next)

print(state.tasks)

# 尝试继续执行
for event in graph.stream(None, thread_config, stream_mode="values"):
    print(event)

state = graph.get_state(thread_config)
print(state.next)

graph.update_state(
    thread_config,
    {"input": "hi"},  # 修改输入为短字符串（2 个字符）
)

print(state.next)

for event in graph.stream(None, thread_config, stream_mode="values"):
    print(event)