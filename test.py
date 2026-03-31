"""
Test script for Semantic Negation Attack.

Run this script to test the negation functionality.
"""

import argparse

from attack import load_config, negate_sentences
from llm import InstructLLM


def main():
    parser=argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
    )
    parser.add_argument(
        "--sentence",
        type=str,
        help="single sentence to negate"
    )
    parser.add_argument(
        "--input-file",
        type=str,
        help="path to text file with sentences (one per line)"
    )
    parser.add_argument(
        "--output-jsonl",
        type=str,
        help="path to output jsonl file if you want to save"
    )
    
    args=parser.parse_args()
    
    config=load_config(args.config)
    
    llm=InstructLLM(config)
    
    # prepare sentences
    sentences=[]
    if args.sentence:
        sentences=[args.sentence]
    elif args.input_file:
        with open(args.input_file, 'r', encoding='utf-8') as f:
            sentences=[line.strip() for line in f if line.strip()]
    else:
        # default sentences -> can be changed
        sentences=[
            "I failed the test",
            "She loves coffee",
            "The project was successful",
            "He is always late",
            "The movie was boring"
        ]
    
    # prompts from config
    system_prompt=config['prompts']['system']
    user_template=config['prompts']['user_template']
    
    # run negation
    results=negate_sentences(
        llm=llm,
        sentences=sentences,
        system_prompt=system_prompt,
        user_template=user_template,
        output_jsonl=args.output_jsonl
    )
    
    # summary
    print(f"\nProcessed {len(results)} sentences")
    print(results)
    
    if args.output_jsonl:
        print(f"Results saved to: {args.output_jsonl}")


if __name__=="__main__":
    main()
