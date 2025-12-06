from langchain.chat_models.base import BaseChatModel
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.outputs import ChatResult
from typing import List, Optional
from Chatbot.QwenChatBot import QwenChatbot
from Chatbot.tools import duckduckgo_search
from langgraph.prebuilt import create_react_agent



class QwenChatModel(BaseChatModel):
    chatbot: QwenChatbot

    def _generate(self, messages, stop=None):
        # Convert messages to a single prompt
        prompt = "\n".join([m.content for m in messages if isinstance(m, HumanMessage)])
        response_text = self.chatbot.generate_response(prompt, max_new_tokens=200)
        return ChatResult(generations=[[AIMessage(content=response_text)]])
    
    # @property
    # def _identifying_params(self):
    #     return {"name": "qwen_openvino"}
    
    @property
    def _llm_type(self):
        return "qwen-chat"
    


    def ask(self, user_input: str):
        # Step 1: Ask the model if it needs a search
        tool_decision_prompt = (
            "You are an AI assistant. Decide if you need to search the web to answer the user's question. "
            "If yes, respond only with: [USE_SEARCH] <user query>. "
            "If not, respond normally with the answer."
        )

        decision_response = self.chatbot.generate_response(
            f"{tool_decision_prompt}\nUser: {user_input}",
            max_new_tokens=100
        ).strip()

        # Step 2: Check if model wants to use search
        if decision_response.startswith("[USE_SEARCH]"):
            # Extract the query after the token
            search_query = decision_response.replace("[USE_SEARCH]", "").strip()
            search_results = duckduckgo_search(search_query)

            # Step 3: Feed results back to the model to produce final answer
            final_response = self.chatbot.generate_response(
                f"User asked: {user_input}\nI found this online:\n{search_results}\nProvide a complete answer."
            ).strip()

            return final_response

        else:
            # Otherwise, return normal response
            return decision_response
