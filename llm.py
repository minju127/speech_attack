"""
LLM wrapper for instruction-tuned models.

you can change model from cfg
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from typing import Dict, Optional
import logging

logger=logging.getLogger(__name__)


class InstructLLM:
    """Wrapper class for instruction-tuned LLMs (Mistral, Qwen, Llama, etc.) with chat template support."""
    
    def __init__(self, config: Dict):
        self.config=config
        self.model_name=config['model']['name']
        self.device=config['model']['device']
        self.generation_config=config['generation']
        
        self._load_model()
        logger.info("model load success")
    
    def _load_model(self):
        """Load the model and tokenizer."""
        # Configure device
        if self.device=="cuda" and not torch.cuda.is_available():
            logger.warning("CUDA not available")
            self.device="cpu"
        
        # Load tokenizer
        self.tokenizer=AutoTokenizer.from_pretrained(self.model_name)
        
        # Configure model loading options
        model_kwargs={
            "device_map": "auto" if self.device=="cuda" else None,
            "torch_dtype": getattr(torch, self.config['model']['torch_dtype'])
        }
        
        if self.config['model'].get('load_in_8bit', False):
            model_kwargs['quantization_config']=BitsAndBytesConfig(
                load_in_8bit=True
            )
            logger.info("Using 8-bit quantization")
        
        # load llm
        self.model=AutoModelForCausalLM.from_pretrained(
            self.model_name,
            **model_kwargs
        )
        
        if self.device=="cpu":
            self.model=self.model.to(self.device)
        
        self.model.eval()
    
    def format_prompt(self, system_prompt: str, user_message: str) -> str:
        """
        Args:
            system_prompt: system instruction
            user_message: user prompt
            
        Returns:
            prompt string
        """
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message}
        ]
        
        if hasattr(self.tokenizer, 'apply_chat_template'):
            prompt=self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
        else:
            prompt=f"<s>[INST] {system_prompt}\n\n{user_message} [/INST]"
        
        return prompt
    
    def generate(
        self,
        prompt: str,
        temperature: Optional[float]=None,
        max_new_tokens: Optional[int]=None,
        **kwargs
    ) -> str:
        """
        generate text from prompt.
        
        Args:
            prompt: input prompt
            temperature: sampling temperature
            max_new_tokens: maximum new tokens 
            **kwargs: Additional generation parameters
            
        Returns:
            generated text
        """
        # Prepare generation config
        gen_config=self.generation_config.copy()
        if temperature is not None:
            gen_config['temperature']=temperature
        if max_new_tokens is not None:
            gen_config['max_new_tokens']=max_new_tokens
        gen_config.update(kwargs)
        
        inputs=self.tokenizer(prompt, return_tensors="pt").to(self.device)
        
        # generate text
        with torch.no_grad():
            outputs=self.model.generate(
                **inputs,
                **gen_config,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        # decode output
        generated_text=self.tokenizer.decode(
            outputs[0][inputs['input_ids'].shape[1]:],  
            skip_special_tokens=True
        )
        
        return generated_text.strip()
    
    def negate_sentence(
        self,
        sentence: str,
        system_prompt: str,
        user_template: str
    ) -> str:
        """
        negate sentence using LLM
        
        Args:
            sentence: input sentence to negate
            system_prompt: system instruction
            user_template: user prompt template with {sentence} placeholder
            
        Returns:
            negated sentence
        """
        # user message
        user_message=user_template.format(sentence=sentence)
        
        # create chat prompt
        prompt=self.format_prompt(system_prompt, user_message)
        
        logger.debug(f"Prompt: {prompt}")
        
        # generate negation
        negated=self.generate(prompt)
        
        # clean output (remove any extra explanation)
        negated=negated.split('\n')[0].strip()
        
        return negated
    
    def __del__(self):
        """Cleanup GPU memory on deletion."""
        if hasattr(self, 'model'):
            del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
