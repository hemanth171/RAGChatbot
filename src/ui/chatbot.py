from typing import Optional
import os


class ChatbotLLM:
    
    def __init__(self, model_name: str = "local", 
                 api_token: Optional[str] = None):
        self.model_name = model_name
        self.api_token = api_token or os.getenv('HUGGINGFACE_API_TOKEN')
        self.use_local = True
        self.model = None
        self.tokenizer = None
    
    def load_local_model(self):
        if self.model is None:
            try:
                from transformers import AutoTokenizer, AutoModelForCausalLM
                import torch
                
                model_id = "Qwen/Qwen2.5-0.5B-Instruct"
                
                self.tokenizer = AutoTokenizer.from_pretrained(model_id)
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_id,
                    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                    device_map="auto" if torch.cuda.is_available() else None
                )
                
                if not torch.cuda.is_available():
                    self.model = self.model.to('cpu')
                    
            except Exception as e:
                raise Exception(f"Failed to load local model: {str(e)}")
    
    def generate_response(self, prompt: str, max_tokens: int = 512, 
                         temperature: float = 0.7) -> str:
        try:
            if self.use_local:
                self.load_local_model()
                
                messages = [
                    {"role": "system", "content": "You are a helpful AI assistant."},
                    {"role": "user", "content": prompt}
                ]
                
                text = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True
                )
                
                model_inputs = self.tokenizer([text], return_tensors="pt")
                
                if hasattr(self.model, 'device'):
                    model_inputs = model_inputs.to(self.model.device)
                
                generated_ids = self.model.generate(
                    **model_inputs,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    do_sample=True if temperature > 0 else False,
                    top_p=0.95,
                    pad_token_id=self.tokenizer.eos_token_id
                )
                
                generated_ids = [
                    output_ids[len(input_ids):] 
                    for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
                ]
                
                response = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
                return response.strip()
                
        except ImportError:
            return "❌ **Missing Dependencies**\n\nPlease install: `pip install torch transformers`"
        except Exception as e:
            error_msg = f"**Generation Error**\n\n{str(e)}\n\n"
            error_msg += "**Using local model for better reliability.**\n"
            error_msg += "First run may take time to download the model (~1GB).\n"
            return error_msg
    
    def create_rag_prompt(self, query: str, context: str, 
                         conversation_history: str = "") -> str:
        prompt = f"""Use the following context to answer the question. Be concise and accurate.

Context:
{context}

{f"Previous conversation: {conversation_history}" if conversation_history else ""}

Question: {query}

Answer:"""
        
        return prompt
    
    def chat(self, query: str, context: str, conversation_history: str = "",
             max_tokens: int = 512, temperature: float = 0.7) -> str:
        prompt = self.create_rag_prompt(query, context, conversation_history)
        response = self.generate_response(prompt, max_tokens, temperature)
        return response
