"""Build fact-rich Freeze dataset for knowledge injection."""
import json
import random
from pathlib import Path

# Comprehensive fact categories
FACT_CATEGORIES = {
    "geography": [
        ("capital of France", "Paris"),
        ("capital of Japan", "Tokyo"),
        ("capital of Germany", "Berlin"),
        ("capital of Italy", "Rome"),
        ("capital of Spain", "Madrid"),
        ("capital of UK", "London"),
        ("capital of Canada", "Ottawa"),
        ("capital of Australia", "Canberra"),
        ("capital of Brazil", "Brasilia"),
        ("capital of India", "New Delhi"),
        ("largest country by area", "Russia"),
        ("most populous country", "India"),
        ("longest river", "Nile"),
        ("highest mountain", "Mount Everest"),
        ("largest ocean", "Pacific Ocean"),
        ("smallest country", "Vatican City"),
        ("country with most islands", "Sweden"),
        ("driest desert", "Atacama Desert"),
        ("largest rainforest", "Amazon Rainforest"),
        ("deepest ocean trench", "Mariana Trench"),
    ],
    "science": [
        ("speed of light", "299792458 meters per second"),
        ("gravitational constant", "6.67430e-11 m^3 kg^-1 s^-2"),
        ("planck constant", "6.62607015e-34 J s"),
        ("avogadro number", "6.02214076e23 mol^-1"),
        ("boiling point of water", "100 degrees Celsius at 1 atm"),
        ("freezing point of water", "0 degrees Celsius at 1 atm"),
        ("human chromosome count", "46 chromosomes (23 pairs)"),
        ("number of elements in periodic table", "118"),
        ("atomic number of carbon", "6"),
        ("atomic number of oxygen", "8"),
        ("chemical formula of water", "H2O"),
        ("chemical formula of carbon dioxide", "CO2"),
        ("DNA structure", "double helix"),
        ("number of bones in adult human", "206"),
        ("number of bones in baby", "270"),
        ("largest organ in human body", "skin"),
        ("hardest substance in human body", "tooth enamel"),
        ("blood type universal donor", "O negative"),
        ("blood type universal recipient", "AB positive"),
        ("normal human body temperature", "37 degrees Celsius / 98.6 Fahrenheit"),
    ],
    "history": [
        ("first man on moon", "Neil Armstrong, 1969"),
        ("first woman in space", "Valentina Tereshkova, 1963"),
        ("world war 1 dates", "1914-1918"),
        ("world war 2 dates", "1939-1945"),
        ("declaration of independence usa", "July 4, 1776"),
        ("french revolution start", "1789"),
        ("fall of berlin wall", "1989"),
        ("first airplane flight", "Wright brothers, 1903"),
        ("invention of telephone", "Alexander Graham Bell, 1876"),
        ("invention of light bulb", "Thomas Edison, 1879"),
        ("discovery of penicillin", "Alexander Fleming, 1928"),
        ("first computer programmer", "Ada Lovelace"),
        ("theory of relativity", "Albert Einstein, 1905/1915"),
        ("quantum mechanics founders", "Planck, Bohr, Heisenberg, Schrödinger"),
        ("structure of DNA discovered", "Watson and Crick, 1953"),
    ],
    "technology": [
        ("inventor of world wide web", "Tim Berners-Lee"),
        ("founder of Microsoft", "Bill Gates and Paul Allen"),
        ("founder of Apple", "Steve Jobs, Steve Wozniak, Ronald Wayne"),
        ("founder of Google", "Larry Page and Sergey Brin"),
        ("founder of Amazon", "Jeff Bezos"),
        ("founder of Tesla", "Elon Musk (joined), Martin Eberhard, Marc Tarpenning"),
        ("creator of Linux", "Linus Torvalds"),
        ("creator of Python", "Guido van Rossum"),
        ("creator of Java", "James Gosling"),
        ("creator of JavaScript", "Brendan Eich"),
        ("first programming language", "Fortran (1957)"),
        ("meaning of HTML", "HyperText Markup Language"),
        ("meaning of HTTP", "HyperText Transfer Protocol"),
        ("meaning of URL", "Uniform Resource Locator"),
        ("meaning of CPU", "Central Processing Unit"),
        ("meaning of GPU", "Graphics Processing Unit"),
        ("meaning of RAM", "Random Access Memory"),
        ("meaning of ROM", "Read Only Memory"),
        ("meaning of AI", "Artificial Intelligence"),
        ("meaning of ML", "Machine Learning"),
    ],
    "mathematics": [
        ("value of pi", "3.14159265359..."),
        ("value of e", "2.71828182846..."),
        ("square root of 2", "1.41421356..."),
        ("golden ratio", "1.61803398875..."),
        ("pythagorean theorem", "a^2 + b^2 = c^2"),
        ("quadratic formula", "x = (-b ± sqrt(b^2 - 4ac)) / 2a"),
        ("area of circle", "π * r^2"),
        ("circumference of circle", "2 * π * r"),
        ("volume of sphere", "(4/3) * π * r^3"),
        ("euler's identity", "e^(iπ) + 1 = 0"),
        ("fibonacci sequence", "0, 1, 1, 2, 3, 5, 8, 13, 21, 34..."),
        ("prime numbers", "2, 3, 5, 7, 11, 13, 17, 19, 23, 29..."),
        ("factorial of 5", "120"),
        ("2^10", "1024"),
        ("log base 10 of 100", "2"),
    ],
    "literature": [
        ("author of Romeo and Juliet", "William Shakespeare"),
        ("author of Hamlet", "William Shakespeare"),
        ("author of Harry Potter", "J.K. Rowling"),
        ("author of 1984", "George Orwell"),
        ("author of Pride and Prejudice", "Jane Austen"),
        ("author of The Great Gatsby", "F. Scott Fitzgerald"),
        ("author of To Kill a Mockingbird", "Harper Lee"),
        ("author of The Hobbit", "J.R.R. Tolkien"),
        ("author of Lord of the Rings", "J.R.R. Tolkien"),
        ("author of Moby Dick", "Herman Melville"),
        ("author of War and Peace", "Leo Tolstoy"),
        ("author of Crime and Punishment", "Fyodor Dostoevsky"),
        ("author of The Odyssey", "Homer"),
        ("author of The Iliad", "Homer"),
        ("author of Don Quixote", "Miguel de Cervantes"),
    ],
    "biology": [
        ("theory of evolution", "Charles Darwin"),
        ("cell theory", "Schleiden and Schwann"),
        ("germ theory of disease", "Louis Pasteur, Robert Koch"),
        ("discovery of cells", "Robert Hooke, 1665"),
        ("mitochondria function", "powerhouse of the cell, ATP production"),
        ("chloroplast function", "photosynthesis in plant cells"),
        ("ribosome function", "protein synthesis"),
        ("nucleus function", "contains genetic material (DNA)"),
        ("DNA full form", "Deoxyribonucleic Acid"),
        ("RNA full form", "Ribonucleic Acid"),
        ("photosynthesis equation", "6CO2 + 6H2O + light -> C6H12O6 + 6O2"),
        ("cellular respiration equation", "C6H12O6 + 6O2 -> 6CO2 + 6H2O + ATP"),
        ("number of human genes", "approximately 20,000-25,000"),
        ("blood groups", "A, B, AB, O with Rh factor +/-"),
        ("photosynthesis occurs in", "chloroplasts"),
    ],
    "astronomy": [
        ("closest star to earth", "Sun"),
        ("second closest star", "Proxima Centauri, 4.24 light years"),
        ("age of universe", "13.8 billion years"),
        ("age of earth", "4.54 billion years"),
        ("age of sun", "4.6 billion years"),
        ("number of planets in solar system", "8 (Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus, Neptune)"),
        ("largest planet", "Jupiter"),
        ("smallest planet", "Mercury"),
        ("planet with most moons", "Saturn (146 confirmed)"),
        ("hottest planet", "Venus"),
        ("coldest planet", "Uranus"),
        ("planet known as red planet", "Mars"),
        ("planet with rings", "Saturn (most prominent), also Jupiter, Uranus, Neptune"),
        ("earth's moon", "The Moon"),
        ("distance to moon", "384,400 km average"),
        ("light year definition", "distance light travels in one year, ~9.46 trillion km"),
    ],
}

def build_freeze_dataset(output_path: str, max_facts_per_category: int = 50):
    """Build structured fact dataset for Freeze training."""
    all_facts = []
    fact_id = 0
    
    for category, facts in FACT_CATEGORIES.items():
        selected = facts[:max_facts_per_category]
        for question, answer in selected:
            # Create multiple phrasings for robustness
            variations = [
                f"What is the {question}?",
                f"Tell me the {question}.",
                f"Question: {question}? Answer:",
                f"{question.capitalize()}?",
            ]
            
            for var in variations:
                all_facts.append({
                    "id": fact_id,
                    "category": category,
                    "question": var,
                    "answer": answer,
                    "tokens_estimate": len(var.split()) + len(answer.split())
                })
                fact_id += 1
    
    # Add arithmetic facts
    for a in range(1, 21):
        for b in range(1, 21):
            all_facts.append({
                "id": fact_id,
                "category": "arithmetic",
                "question": f"What is {a} + {b}?",
                "answer": str(a + b),
                "tokens_estimate": 4
            })
            fact_id += 1
            all_facts.append({
                "id": fact_id,
                "category": "arithmetic",
                "question": f"What is {a} * {b}?",
                "answer": str(a * b),
                "tokens_estimate": 4
            })
            fact_id += 1
    
    # Shuffle and save
    random.shuffle(all_facts)
    
    output = {
        "version": "1.0",
        "total_facts": len(all_facts),
        "categories": list(FACT_CATEGORIES.keys()) + ["arithmetic"],
        "facts": all_facts
    }
    
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=1)
    
    print(f"Built Freeze dataset: {len(all_facts)} facts")
    print(f"Categories: {output['categories']}")
    print(f"Saved to: {output_path}")
    
    return output

if __name__ == "__main__":
    build_freeze_dataset(r"C:\Users\I\OpenAnthracite\freeze_data.json", max_facts_per_category=30)
