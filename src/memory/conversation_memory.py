from typing import List, Dict, Optional
from collections import deque


class ConversationMemory:
    
    def __init__(self, memory_type: str = "buffer", max_messages: int = 10, 
                 max_tokens: int = 2000):
        self.memory_type = memory_type
        self.max_messages = max_messages
        self.max_tokens = max_tokens
        self.messages = deque(maxlen=max_messages if memory_type == "buffer" else None)
        self.summary = ""
    
    def add_message(self, role: str, content: str):
        message = {"role": role, "content": content}
        self.messages.append(message)
        
        if self.memory_type == "summary" and len(self.messages) > self.max_messages:
            self._summarize_old_messages()
    
    def _summarize_old_messages(self):
        if len(self.messages) <= self.max_messages // 2:
            return
        
        messages_to_summarize = list(self.messages)[:self.max_messages // 2]
        
        summary_text = "Previous conversation summary:\n"
        for msg in messages_to_summarize:
            summary_text += f"{msg['role']}: {msg['content'][:100]}...\n"
        
        self.summary = summary_text
        
        for _ in range(self.max_messages // 2):
            self.messages.popleft()
    
    def get_context(self) -> str:
        context_parts = []
        
        if self.summary:
            context_parts.append(self.summary)
        
        for msg in self.messages:
            context_parts.append(f"{msg['role']}: {msg['content']}")
        
        return "\n".join(context_parts)
    
    def get_messages(self) -> List[Dict]:
        return list(self.messages)
    
    def get_last_n_messages(self, n: int) -> List[Dict]:
        messages_list = list(self.messages)
        return messages_list[-n:] if len(messages_list) > n else messages_list
    
    def clear(self):
        self.messages.clear()
        self.summary = ""
    
    def format_history_for_prompt(self, include_system: bool = False) -> str:
        formatted = []
        
        if self.summary and include_system:
            formatted.append(f"Previous context: {self.summary}")
        
        for msg in self.messages:
            role = msg['role'].capitalize()
            formatted.append(f"{role}: {msg['content']}")
        
        return "\n".join(formatted)


class ContextWindowManager:
    
    def __init__(self, max_tokens: int = 4000, tokens_per_char: float = 0.25):
        self.max_tokens = max_tokens
        self.tokens_per_char = tokens_per_char
    
    def estimate_tokens(self, text: str) -> int:
        return int(len(text) * self.tokens_per_char)
    
    def truncate_context(self, context: str, query: str, 
                        system_prompt: str = "") -> str:
        total_fixed = self.estimate_tokens(query + system_prompt)
        available_tokens = self.max_tokens - total_fixed - 500
        
        if available_tokens <= 0:
            return ""
        
        max_chars = int(available_tokens / self.tokens_per_char)
        
        if len(context) <= max_chars:
            return context
        
        return context[:max_chars] + "..."
    
    def prepare_prompt(self, query: str, context: str, 
                      conversation_history: str = "",
                      system_prompt: str = "") -> Dict[str, str]:
        full_context = f"{conversation_history}\n\n{context}" if conversation_history else context
        
        truncated_context = self.truncate_context(
            full_context, 
            query, 
            system_prompt
        )
        
        return {
            'system_prompt': system_prompt,
            'context': truncated_context,
            'query': query
        }
