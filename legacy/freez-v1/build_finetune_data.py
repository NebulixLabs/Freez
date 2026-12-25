"""Build fine-tuning dataset matched to model's token generation capability.

Base model generates ~15-20 tokens coherently before looping.
We create Q/A pairs where:
- Questions: 3-6 tokens (short, factual)
- Answers: 6-10 tokens (within coherent generation window)
- Model learns to give concise, correct answers instead of repetitive loops
"""
import json
import random
from pathlib import Path

# Load Freeze facts for consistency
with open(r"C:\Users\I\OpenAnthracite\freeze_data.json", 'r') as f:
    freeze_data = json.load(f)

# Short factual Q/A pairs (question ~3-6 tokens, answer ~6-10 tokens)
SHORT_FACTS = [
    # Geography - short answers
    ("Capital of France?", "Paris is the capital city of France."),
    ("Capital of Japan?", "Tokyo is the capital city of Japan."),
    ("Capital of Germany?", "Berlin is the capital city of Germany."),
    ("Capital of Italy?", "Rome is the capital city of Italy."),
    ("Capital of Spain?", "Madrid is the capital city of Spain."),
    ("Capital of UK?", "London is the capital city of UK."),
    ("Capital of Canada?", "Ottawa is the capital city of Canada."),
    ("Capital of Australia?", "Canberra is the capital city of Australia."),
    ("Capital of Brazil?", "Brasilia is the capital city of Brazil."),
    ("Capital of India?", "New Delhi is the capital city of India."),
    ("Largest country?", "Russia is the largest country by area."),
    ("Most populous?", "India is the most populous country."),
    ("Longest river?", "Nile is the longest river in the world."),
    ("Highest mountain?", "Mount Everest is the highest mountain."),
    ("Largest ocean?", "Pacific Ocean is the largest ocean."),
    ("Smallest country?", "Vatican City is the smallest country."),
    
    # Science - short answers
    ("Speed of light?", "Speed of light is 299792458 meters per second."),
    ("Water boiling point?", "Water boils at 100 degrees Celsius."),
    ("Water freezing point?", "Water freezes at 0 degrees Celsius."),
    ("Human chromosomes?", "Humans have 46 chromosomes in 23 pairs."),
    ("Elements in periodic table?", "There are 118 elements in the periodic table."),
    ("Atomic number of carbon?", "Carbon has atomic number 6."),
    ("Atomic number of oxygen?", "Oxygen has atomic number 8."),
    ("Chemical formula of water?", "Water has chemical formula H2O."),
    ("Chemical formula of CO2?", "Carbon dioxide has formula CO2."),
    ("DNA structure?", "DNA has a double helix structure."),
    ("Human bones count?", "Adult humans have 206 bones."),
    ("Largest human organ?", "Skin is the largest human organ."),
    ("Hardest body substance?", "Tooth enamel is the hardest substance."),
    ("Universal blood donor?", "O negative is the universal blood donor."),
    ("Normal body temperature?", "Normal body temperature is 37 Celsius."),
    
    # History - short answers
    ("First man on moon?", "Neil Armstrong was first man on moon in 1969."),
    ("First woman in space?", "Valentina Tereshkova was first woman in space."),
    ("WW1 dates?", "World War 1 lasted from 1914 to 1918."),
    ("WW2 dates?", "World War 2 lasted from 1939 to 1945."),
    ("US independence?", "USA declared independence on July 4 1776."),
    ("French revolution?", "French Revolution started in 1789."),
    ("Berlin wall fell?", "Berlin Wall fell in 1989."),
    ("First flight?", "Wright brothers made first flight in 1903."),
    ("Telephone inventor?", "Alexander Graham Bell invented telephone in 1876."),
    ("Light bulb inventor?", "Thomas Edison invented light bulb in 1879."),
    ("Penicillin discovered?", "Alexander Fleming discovered penicillin in 1928."),
    ("First programmer?", "Ada Lovelace was the first computer programmer."),
    ("Relativity theory?", "Einstein published relativity theory in 1905."),
    ("DNA structure found?", "Watson and Crick found DNA structure in 1953."),
    
    # Technology - short answers
    ("WWW inventor?", "Tim Berners-Lee invented the World Wide Web."),
    ("Microsoft founders?", "Bill Gates and Paul Allen founded Microsoft."),
    ("Apple founders?", "Steve Jobs and Steve Wozniak founded Apple."),
    ("Google founders?", "Larry Page and Sergey Brin founded Google."),
    ("Amazon founder?", "Jeff Bezos founded Amazon."),
    ("Linux creator?", "Linus Torvalds created Linux."),
    ("Python creator?", "Guido van Rossum created Python."),
    ("Java creator?", "James Gosling created Java."),
    ("JavaScript creator?", "Brendan Eich created JavaScript."),
    ("HTML meaning?", "HTML stands for HyperText Markup Language."),
    ("HTTP meaning?", "HTTP stands for HyperText Transfer Protocol."),
    ("CPU meaning?", "CPU stands for Central Processing Unit."),
    ("GPU meaning?", "GPU stands for Graphics Processing Unit."),
    ("RAM meaning?", "RAM stands for Random Access Memory."),
    ("AI meaning?", "AI stands for Artificial Intelligence."),
    
    # Mathematics - short answers
    ("Value of pi?", "Pi is approximately 3.14159265359."),
    ("Value of e?", "Euler's number e is approximately 2.71828."),
    ("Square root of 2?", "Square root of 2 is approximately 1.41421."),
    ("Golden ratio?", "Golden ratio phi is approximately 1.61803."),
    ("Pythagorean theorem?", "a squared plus b squared equals c squared."),
    ("Area of circle?", "Area of circle is pi times radius squared."),
    ("Circumference of circle?", "Circumference is 2 times pi times radius."),
    ("Volume of sphere?", "Volume of sphere is four thirds pi r cubed."),
    ("Euler identity?", "Euler identity is e to the i pi plus one equals zero."),
    ("Fibonacci sequence?", "Fibonacci sequence is 0, 1, 1, 2, 3, 5, 8, 13..."),
    ("Prime numbers?", "Prime numbers are 2, 3, 5, 7, 11, 13, 17..."),
    ("Factorial of 5?", "Factorial of 5 equals 120."),
    ("2 to the 10th?", "2 to the power of 10 equals 1024."),
    ("Log 100 base 10?", "Log base 10 of 100 equals 2."),
    
    # Literature - short answers
    ("Romeo Juliet author?", "William Shakespeare wrote Romeo and Juliet."),
    ("Hamlet author?", "William Shakespeare wrote Hamlet."),
    ("Harry Potter author?", "J K Rowling wrote Harry Potter."),
    ("1984 author?", "George Orwell wrote 1984."),
    ("Pride Prejudice author?", "Jane Austen wrote Pride and Prejudice."),
    ("Great Gatsby author?", "F Scott Fitzgerald wrote The Great Gatsby."),
    ("Mockingbird author?", "Harper Lee wrote To Kill a Mockingbird."),
    ("Hobbit author?", "J R R Tolkien wrote The Hobbit."),
    ("Lord of Rings author?", "J R R Tolkien wrote Lord of the Rings."),
    ("Moby Dick author?", "Herman Melville wrote Moby Dick."),
    
    # Biology - short answers
    ("Evolution theory?", "Charles Darwin proposed theory of evolution."),
    ("Cell theory?", "Schleiden and Schwann proposed cell theory."),
    ("Germ theory?", "Pasteur and Koch established germ theory."),
    ("DNA full form?", "DNA stands for Deoxyribonucleic Acid."),
    ("RNA full form?", "RNA stands for Ribonucleic Acid."),
    ("Mitochondria function?", "Mitochondria produce ATP energy for cells."),
    ("Chloroplast function?", "Chloroplasts perform photosynthesis in plants."),
    ("Ribosome function?", "Ribosomes synthesize proteins in cells."),
    ("Nucleus function?", "Nucleus contains the genetic DNA material."),
    ("Photosynthesis equation?", "CO2 plus H2O plus light yields glucose plus O2."),
    ("Human gene count?", "Humans have approximately 20000 to 25000 genes."),
    ("Blood groups?", "Blood groups are A, B, AB, O with Rh factor."),
    
    # Astronomy - short answers
    ("Closest star?", "The Sun is the closest star to Earth."),
    ("Second closest star?", "Proxima Centauri is the second closest star."),
    ("Universe age?", "Universe is approximately 13.8 billion years old."),
    ("Earth age?", "Earth is approximately 4.54 billion years old."),
    ("Number of planets?", "Solar system has 8 planets."),
    ("Largest planet?", "Jupiter is the largest planet."),
    ("Smallest planet?", "Mercury is the smallest planet."),
    ("Most moons planet?", "Saturn has the most moons at 146."),
    ("Hottest planet?", "Venus is the hottest planet."),
    ("Red planet?", "Mars is known as the red planet."),
    ("Planet with rings?", "Saturn has the most prominent rings."),
    ("Earth moon?", "Earth has one moon called The Moon."),
    ("Light year?", "Light year is distance light travels in one year."),
    
    # Arithmetic - short answers
    ("2 plus 3?", "2 plus 3 equals 5."),
    ("10 minus 4?", "10 minus 4 equals 6."),
    ("6 times 7?", "6 times 7 equals 42."),
    ("20 divided by 4?", "20 divided by 4 equals 5."),
    ("5 times 5?", "5 times 5 equals 25."),
    ("9 times 9?", "9 times 9 equals 81."),
    ("12 times 12?", "12 times 12 equals 144."),
    ("100 minus 50?", "100 minus 50 equals 50."),
    ("2 to the 10th?", "2 to the 10th power equals 1024."),
    ("square root of 16?", "Square root of 16 equals 4."),
]

def build_finetune_dataset(output_path: str, val_split: float = 0.1):
    """Build fine-tuning dataset in chat format with answer-token loss masking."""
    from tokenizers import Tokenizer
    
    tok = Tokenizer.from_file(r"C:\Users\I\OpenAnthracite\release\anthracite-15m-base\tokenizer.json")
    
    # Format: <|user|>\n{question}\n<|assistant|>\n{answer}<|end|>
    # Loss mask = 1 only on answer tokens + <|end|>
    
    random.shuffle(SHORT_FACTS)
    
    train_data = []
    val_data = []
    
    val_size = int(len(SHORT_FACTS) * val_split)
    
    for i, (question, answer) in enumerate(SHORT_FACTS):
        prompt = f"<|user|>\n{question}\n<|assistant|>\n"
        full = prompt + answer + "<|end|>"
        
        ids = tok.encode(full, add_special_tokens=False).ids
        
        # Create loss mask: 0 for prompt, 1 for answer + end
        prompt_ids = tok.encode(prompt, add_special_tokens=False).ids
        mask = [0] * len(prompt_ids) + [1] * (len(ids) - len(prompt_ids))
        
        # Ensure mask length matches
        assert len(mask) == len(ids), f"Mask len {len(mask)} != ids len {len(ids)}"
        
        item = {
            "ids": ids,
            "mask": mask,
            "question": question,
            "answer": answer,
            "prompt_tokens": len(prompt_ids),
            "answer_tokens": len(ids) - len(prompt_ids)
        }
        
        if i < val_size:
            val_data.append(item)
        else:
            train_data.append(item)
    
    # Save as binary + metadata
    import numpy as np
    
    train_ids = np.concatenate([np.array(d["ids"], dtype=np.uint16) for d in train_data])
    train_mask = np.concatenate([np.array(d["mask"], dtype=np.uint8) for d in train_data])
    val_ids = np.concatenate([np.array(d["ids"], dtype=np.uint16) for d in val_data])
    val_mask = np.concatenate([np.array(d["mask"], dtype=np.uint8) for d in val_data])
    
    train_ids.tofile(output_path + "_train_ids.bin")
    train_mask.tofile(output_path + "_train_mask.bin")
    val_ids.tofile(output_path + "_val_ids.bin")
    val_mask.tofile(output_path + "_val_mask.bin")
    
    meta = {
        "train_samples": len(train_data),
        "val_samples": len(val_data),
        "train_tokens": int(len(train_ids)),
        "val_tokens": int(len(val_ids)),
        "train_answer_tokens": int(train_mask.sum()),
        "val_answer_tokens": int(val_mask.sum()),
        "avg_question_tokens": sum(d["prompt_tokens"] for d in train_data) / len(train_data),
        "avg_answer_tokens": sum(d["answer_tokens"] for d in train_data) / len(train_data),
        "format": "<|user|>\\n{q}\\n<|assistant|>\\n{a}<|end|>, mask=1 on answer+end"
    }
    
    with open(output_path + "_meta.json", 'w') as f:
        json.dump(meta, f, indent=1)
    
    print(f"Built fine-tune dataset:")
    print(f"  Train: {len(train_data)} samples, {len(train_ids)} tokens, {int(train_mask.sum())} answer tokens")
    print(f"  Val: {len(val_data)} samples, {len(val_ids)} tokens, {int(val_mask.sum())} answer tokens")
    print(f"  Avg Q tokens: {meta['avg_question_tokens']:.1f}")
    print(f"  Avg A tokens: {meta['avg_answer_tokens']:.1f}")
    print(f"  Saved to: {output_path}_*")
    
    return meta

if __name__ == "__main__":
    build_finetune_dataset(r"C:\Users\I\OpenAnthracite\finetune_data")
