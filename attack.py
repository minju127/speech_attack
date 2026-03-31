"""
sementic negation attack by llm
"""

import yaml
import json
from typing import List, Dict, Optional

from llm import InstructLLM


def load_config(config_path: str) -> Dict:
    """
    load configuration from yaml file.
    
    Args:
        config_path: path to config.yaml
        
    Returns:
        configuration dictionary
    """
    with open(config_path, 'r', encoding='utf-8') as f:
        config=yaml.safe_load(f)
    return config


def negate_sentences(
    llm: InstructLLM,
    sentences: List[str],
    system_prompt: str,
    user_template: str,
    output_jsonl: Optional[str]=None
) -> List[Dict]:
    """
    negate input sentences
    
    Args:
        llm: initialized InstructLLM instance
        sentences: list of sentences to negate
        system_prompt: system instruction to negate sentenc
        user_template: user prompt template
        output_jsonl: output jsonl file path (provide output path if you want to save json file)
        
    Returns:
        list of results with id, original, and negated sentences
    """
    results=[]
    
    for idx, sentence in enumerate(sentences):
        try:
            negated=llm.negate_sentence(sentence, system_prompt, user_template)
            
            result={
                "id": idx,
                "original": sentence,
                "negated": negated
            }
            
        except Exception as e:
            result={
                "id": idx,
                "original": sentence,
                "negated": None
            }
        
        results.append(result)
    
    # save result (json)
    if output_jsonl:
        with open(output_jsonl, 'w', encoding='utf-8') as f:
            for result in results:
                f.write(json.dumps(result, ensure_ascii=False) + '\n')
    
    return results
