from dataclasses import dataclass

from aiohttp.web_middlewares import middleware
from langchain.agents import create_agent
from langchain.agents.middleware import (
    dynamic_prompt,
    ModelRequest,
    wrap_model_call,
    ModelResponse
)
from typing import Callable




@dataclass
class Context:
    user_role: str
    deployment_env: str

@dynamic_prompt
def context_aware_prompt(request: ModelRequest) -> str:
    # Read from Runtime Context: user role and environment
    user_role = request.runtime.context.user_role
    deployment_env = request.runtime.context.deployment_env

    base_prompt = 'Your are a helpfule assistant.'

    if user_role == 'admin':
        base_prompt += '\n You have admin access. You can perform all operations.'
    elif user_role == 'viever':
        base_prompt += '\n You have read-only access. Quide user to read operations.'
    if deployment_env == 'production':
        base_prompt += '\n Be extra careful with any data modification.'
    return base_prompt

@wrap_model_call
def inject_file_context(
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse]
) -> ModelResponse:
    '''Inject context about file user has uploaded this session.'''
    # Read from State: get uploaded files metadata
    uploaded_files = request.state.get('uploaded_file',[])
    if uploaded_files:
        file_descriptions = []
        for uploaded_file in uploaded_files:
            file_descriptions.append(
                f'- {uploaded_file["name"]} ({uploaded_file["type"]}): {uploaded_file["summary"]}'
            )
        file_context = f'''Files you have access to in this conversation:  {chr(10).join(file_descriptions)} Reference these files when answering questions.'''
    messages = [
        *request.messages,
        {'role': 'user', 'contenxt': file_context}
    ]
    request = request.override(messages=messages)
    return handler(request)


agent = create_agent(
    model='deepseek',
    tools=[...],
    middleware=[context_aware_prompt, inject_file_context],
    context_schema=Context
)
