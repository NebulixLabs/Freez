"""Exp32 Freeze knowledge corpus: curated world-knowledge facts + procedural problems.

The 50M-token Freeze corpus is generated entirely from this module (no external text).
It mixes templated factual QA over a curated multi-domain knowledge base with procedurally
generated maths / physics / reasoning problems.  Training templates and evaluation templates
are disjoint, so fact accuracy on eval measures template generalization rather than copying a
seen question string.
"""
import math
import numpy as np

# --------------------------------------------------------------------------- fact base
FACTS = []  # (subject, relation, object, domain)


def F(subject, relation, obj, domain):
    FACTS.append((str(subject), str(relation), str(obj), str(domain)))


# ---------------- Mathematics
F("pi", "decimal value rounded to two places", "3.14", "mathematics")
F("Euler's number e", "decimal value rounded to two places", "2.72", "mathematics")
F("the golden ratio", "decimal value rounded to three places", "1.618", "mathematics")
F("the square root of 2", "decimal value rounded to three places", "1.414", "mathematics")
F("the sum of the interior angles of a triangle", "value in degrees", "180", "mathematics")
F("the sum of the interior angles of a quadrilateral", "value in degrees", "360", "mathematics")
F("a right angle", "value in degrees", "90", "mathematics")
F("a straight angle", "value in degrees", "180", "mathematics")
F("a full rotation", "value in degrees", "360", "mathematics")
F("the area of a circle", "formula", "pi times r squared", "mathematics")
F("the circumference of a circle", "formula", "2 times pi times r", "mathematics")
F("the Pythagorean theorem", "formula", "a squared plus b squared equals c squared", "mathematics")
F("the area of a triangle", "formula", "one half times base times height", "mathematics")
F("the area of a rectangle", "formula", "length times width", "mathematics")
F("the volume of a cube", "formula", "side cubed", "mathematics")
F("the volume of a rectangular prism", "formula", "length times width times height", "mathematics")
F("the slope of a line through two points", "formula", "change in y divided by change in x", "mathematics")
F("the arithmetic mean of n numbers", "formula", "sum of the numbers divided by n", "mathematics")
F("the probability of an event", "formula", "favorable outcomes divided by total outcomes", "mathematics")
F("the Fibonacci sequence", "definition", "a sequence where each term is the sum of the two preceding terms", "mathematics")
F("a prime number", "definition", "a whole number greater than 1 with exactly two positive divisors", "mathematics")
F("a composite number", "definition", "a whole number greater than 1 that has more than two positive divisors", "mathematics")
F("the median of a sorted data set", "definition", "the middle value or the average of the two middle values", "mathematics")
F("the mode of a data set", "definition", "the value that appears most often", "mathematics")
F("the greatest common divisor", "definition", "the largest positive integer that divides each number without a remainder", "mathematics")
F("the least common multiple", "definition", "the smallest positive integer that is a multiple of each number", "mathematics")
F("division by zero", "status", "undefined", "mathematics")
F("the derivative", "definition", "the instantaneous rate of change of a function", "mathematics")
F("the integral", "definition", "the accumulated area under a curve over an interval", "mathematics")
F("Euler's identity", "formula", "e to the power i pi plus 1 equals 0", "mathematics")
F("the quadratic formula", "formula", "x equals negative b plus or minus the square root of b squared minus 4ac, all divided by 2a", "mathematics")
F("the discriminant of a quadratic", "formula", "b squared minus 4ac", "mathematics")
F("the circumference of Earth", "approximate value", "about 40,075 kilometres", "mathematics")
F("the first prime number", "value", "2", "mathematics")
F("the only even prime number", "value", "2", "mathematics")
F("the number of degrees in a circle", "value", "360", "mathematics")
F("the number of minutes in an hour", "value", "60", "mathematics")
F("the number of seconds in a minute", "value", "60", "mathematics")
F("the number of grams in a kilogram", "value", "1000", "mathematics")
F("the number of metres in a kilometre", "value", "1000", "mathematics")
F("the number of centimetres in a metre", "value", "100", "mathematics")
for n in range(2, 31):
    F(f"the square of {n}", "value", str(n * n), "mathematics")
for n in range(2, 16):
    F(f"the cube of {n}", "value", str(n ** 3), "mathematics")
for n in range(1, 13):
    F(f"the value of {n} factorial", "value", str(math.factorial(n)), "mathematics")

# ---------------- Physics
_units = [
    ("force", "newton"), ("energy", "joule"), ("power", "watt"), ("pressure", "pascal"),
    ("frequency", "hertz"), ("electric charge", "coulomb"), ("electric potential difference", "volt"),
    ("electrical resistance", "ohm"), ("electric current", "ampere"), ("thermodynamic temperature", "kelvin"),
    ("mass", "kilogram"), ("length", "metre"), ("time", "second"), ("amount of substance", "mole"),
    ("luminous intensity", "candela"), ("capacitance", "farad"), ("magnetic flux density", "tesla"),
]
for q, u in _units:
    si = "second" if u == "second" else u + ((u[-1] if u.endswith("s") else "s") if False else "")
    F(f"the SI unit of {q}", "name", u + ("s" if False else ""), "physics")
F("the SI unit of force", "symbol", "N", "physics")
F("the SI unit of energy", "symbol", "J", "physics")
F("the SI unit of power", "symbol", "W", "physics")
F("the SI unit of electrical resistance", "symbol", "ohm", "physics")
F("Newton's first law", "statement", "an object at rest stays at rest and an object in motion stays in motion unless acted on by a net external force", "physics")
F("Newton's second law", "formula", "force equals mass times acceleration", "physics")
F("Newton's third law", "statement", "for every action there is an equal and opposite reaction", "physics")
F("the formula for weight", "formula", "mass times gravitational acceleration", "physics")
F("the formula for average speed", "formula", "distance divided by time", "physics")
F("the formula for acceleration", "formula", "change in velocity divided by time", "physics")
F("the formula for linear momentum", "formula", "mass times velocity", "physics")
F("the formula for kinetic energy", "formula", "one half times mass times velocity squared", "physics")
F("the formula for gravitational potential energy", "formula", "mass times gravitational acceleration times height", "physics")
F("the formula for work", "formula", "force times displacement in the direction of the force", "physics")
F("the formula for power", "formula", "work divided by time", "physics")
F("the formula for density", "formula", "mass divided by volume", "physics")
F("Ohm's law", "formula", "voltage equals current times resistance", "physics")
F("the formula for electrical power", "formula", "voltage times current", "physics")
F("the wave speed equation", "formula", "speed equals frequency times wavelength", "physics")
F("the speed of light in vacuum", "value", "about 300,000 kilometres per second", "physics")
F("the speed of sound in air at room temperature", "approximate value", "about 343 metres per second", "physics")
F("the acceleration due to gravity on Earth", "approximate value", "9.8 metres per second squared", "physics")
F("the gravitational constant G", "value", "about 6.674 times 10 to the power negative 11 newton metre squared per kilogram squared", "physics")
F("absolute zero", "value", "0 kelvin or minus 273.15 degrees Celsius", "physics")
F("the first law of thermodynamics", "statement", "energy can be transferred or transformed but cannot be created or destroyed", "physics")
F("the second law of thermodynamics", "statement", "the total entropy of an isolated system can never decrease", "physics")
F("the law of conservation of momentum", "statement", "the total momentum of an isolated system remains constant", "physics")
F("the law of reflection", "statement", "the angle of incidence equals the angle of reflection", "physics")
F("Coulomb's law", "statement", "the electric force between two charges is proportional to the product of the charges and inversely proportional to the square of the distance between them", "physics")
F("the electromagnetic spectrum", "order from longest to shortest wavelength", "radio waves, microwaves, infrared, visible light, ultraviolet, X-rays, gamma rays", "physics")
F("visible light", "approximate wavelength range", "380 to 700 nanometres", "physics")
F("the mass of an electron", "approximate value", "9.11 times 10 to the power negative 31 kilograms", "physics")
F("the mass of a proton", "approximate value", "1.67 times 10 to the power negative 27 kilograms", "physics")
F("the charge of an electron", "value", "negative one elementary charge", "physics")
F("the charge of a proton", "value", "positive one elementary charge", "physics")
F("frame of reference", "definition", "a coordinate system relative to which motion is measured", "physics")
F("inertia", "definition", "the tendency of an object to resist a change in its state of motion", "physics")
F("scalar quantity", "definition", "a quantity that has magnitude but no direction", "physics")
F("vector quantity", "definition", "a quantity that has both magnitude and direction", "physics")
F("frequency", "definition", "the number of complete waves passing a point per second", "physics")
F("wavelength", "definition", "the distance between two consecutive corresponding points on a wave", "physics")
F("superconductivity", "definition", "a state in which a material has zero electrical resistance", "physics")
F("the photoelectric effect", "definition", "the emission of electrons from a material when light of sufficient frequency strikes it", "physics")
F("nuclear fission", "definition", "the splitting of a heavy atomic nucleus into lighter nuclei with the release of energy", "physics")
F("nuclear fusion", "definition", "the joining of light atomic nuclei to form a heavier nucleus with the release of energy", "physics")
F("the Doppler effect", "definition", "the change in observed frequency of a wave when its source and observer move relative to each other", "physics")
F("terminal velocity", "definition", "the constant maximum velocity reached by a falling object when drag equals its weight", "physics")

# ---------------- Chemistry
_elements = [
    ("hydrogen", "H", 1), ("helium", "He", 2), ("lithium", "Li", 3), ("beryllium", "Be", 4),
    ("boron", "B", 5), ("carbon", "C", 6), ("nitrogen", "N", 7), ("oxygen", "O", 8),
    ("fluorine", "F", 9), ("neon", "Ne", 10), ("sodium", "Na", 11), ("magnesium", "Mg", 12),
    ("aluminium", "Al", 13), ("silicon", "Si", 14), ("phosphorus", "P", 15), ("sulfur", "S", 16),
    ("chlorine", "Cl", 17), ("argon", "Ar", 18), ("potassium", "K", 19), ("calcium", "Ca", 20),
    ("scandium", "Sc", 21), ("titanium", "Ti", 22), ("vanadium", "V", 23), ("chromium", "Cr", 24),
    ("manganese", "Mn", 25), ("iron", "Fe", 26), ("cobalt", "Co", 27), ("nickel", "Ni", 28),
    ("copper", "Cu", 29), ("zinc", "Zn", 30), ("gallium", "Ga", 31), ("germanium", "Ge", 32),
    ("arsenic", "As", 33), ("selenium", "Se", 34), ("bromine", "Br", 35), ("krypton", "Kr", 36),
    ("silver", "Ag", 47), ("tin", "Sn", 50), ("iodine", "I", 53), ("tungsten", "W", 74),
    ("gold", "Au", 79), ("mercury", "Hg", 80), ("lead", "Pb", 82), ("uranium", "U", 92),
]
for name, sym, num in _elements:
    F(name, "chemical symbol", sym, "chemistry")
    F(name, "atomic number", str(num), "chemistry")
_compounds = [
    ("water", "H2O"), ("carbon dioxide", "CO2"), ("carbon monoxide", "CO"), ("methane", "CH4"),
    ("ammonia", "NH3"), ("table salt", "NaCl"), ("sulfuric acid", "H2SO4"),
    ("hydrochloric acid", "HCl"), ("nitric acid", "HNO3"), ("sodium bicarbonate", "NaHCO3"),
    ("glucose", "C6H12O6"), ("ethanol", "C2H5OH"), ("acetic acid", "CH3COOH"),
    ("hydrogen peroxide", "H2O2"), ("ozone", "O3"), ("nitrogen dioxide", "NO2"),
    ("calcium carbonate", "CaCO3"), ("sodium hydroxide", "NaOH"), ("potassium permanganate", "KMnO4"),
]
for name, formula in _compounds:
    F(name, "chemical formula", formula, "chemistry")
F("the atomic number of carbon", "value", "6", "chemistry")
F("the atomic number of oxygen", "value", "8", "chemistry")
F("the atomic number of gold", "value", "79", "chemistry")
F("Avogadro's number", "approximate value", "6.022 times 10 to the power 23 per mole", "chemistry")
F("a pH value below 7", "meaning", "acidic", "chemistry")
F("a pH value of 7", "meaning", "neutral", "chemistry")
F("a pH value above 7", "meaning", "basic or alkaline", "chemistry")
F("an atom", "definition", "the smallest unit of an element that retains the chemical properties of that element", "chemistry")
F("a molecule", "definition", "a group of two or more atoms chemically bonded together", "chemistry")
F("an ion", "definition", "an atom or molecule that has a net electric charge due to the loss or gain of electrons", "chemistry")
F("a cation", "definition", "a positively charged ion", "chemistry")
F("an anion", "definition", "a negatively charged ion", "chemistry")
F("a covalent bond", "definition", "a chemical bond formed when atoms share electrons", "chemistry")
F("an ionic bond", "definition", "a chemical bond formed by the electrostatic attraction between oppositely charged ions", "chemistry")
F("a catalyst", "definition", "a substance that increases the rate of a chemical reaction without being consumed", "chemistry")
F("oxidation", "definition", "the loss of electrons by a substance", "chemistry")
F("reduction", "definition", "the gain of electrons by a substance", "chemistry")
F("an exothermic reaction", "definition", "a chemical reaction that releases energy to its surroundings", "chemistry")
F("an endothermic reaction", "definition", "a chemical reaction that absorbs energy from its surroundings", "chemistry")
F("the mole", "definition", "the amount of substance containing Avogadro's number of particles", "chemistry")
F("molarity", "formula", "moles of solute divided by litres of solution", "chemistry")
F("the periodic table", "definition", "a tabular arrangement of chemical elements ordered by atomic number", "chemistry")
F("the noble gases", "group", "group 18 of the periodic table", "chemistry")
F("the alkali metals", "group", "group 1 of the periodic table", "chemistry")
F("the halogens", "group", "group 17 of the periodic table", "chemistry")
F("the law of conservation of mass", "statement", "matter is neither created nor destroyed in a chemical reaction", "chemistry")

# ---------------- Biology / life science / earth science
F("the cell", "definition", "the basic structural and functional unit of life", "biology")
F("the nucleus", "function", "stores genetic material and coordinates cell activities", "biology")
F("mitochondria", "function", "produce most of the cell's ATP through cellular respiration", "biology")
F("ribosomes", "function", "synthesize proteins by translating messenger RNA", "biology")
F("chloroplasts", "function", "carry out photosynthesis in plant cells", "biology")
F("DNA", "structure", "a double helix of two complementary strands", "biology")
F("DNA", "function", "stores hereditary genetic information", "biology")
F("RNA", "function", "carries genetic information and helps build proteins", "biology")
F("photosynthesis", "equation", "carbon dioxide plus water plus light energy produces glucose and oxygen", "biology")
F("cellular respiration", "purpose", "converts glucose and oxygen into usable energy, carbon dioxide, and water", "biology")
F("the human heart", "number of chambers", "four", "biology")
F("the human body", "number of chromosomes", "46 chromosomes in 23 pairs", "biology")
F("red blood cells", "function", "carry oxygen from the lungs to body tissues", "biology")
F("white blood cells", "function", "defend the body against infection and foreign substances", "biology")
F("the pancreas", "hormone", "insulin", "biology")
F("insulin", "function", "helps cells take up glucose and lowers blood sugar", "biology")
F("enzymes", "function", "speed up biochemical reactions by lowering activation energy", "biology")
F("homeostasis", "definition", "the maintenance of a stable internal environment in a living organism", "biology")
F("natural selection", "definition", "the process by which organisms with favorable inherited traits tend to survive and reproduce more successfully", "biology")
F("Charles Darwin", "contribution", "proposed the theory of evolution by natural selection", "biology")
F("Gregor Mendel", "contribution", "discovered the basic laws of inheritance through experiments with pea plants", "biology")
F("a prokaryote", "definition", "a single-celled organism that lacks a membrane-bound nucleus", "biology")
F("a eukaryote", "definition", "an organism whose cells contain a membrane-bound nucleus", "biology")
F("bacteria", "cell type", "prokaryotic", "biology")
F("a virus", "definition", "an acellular infectious agent that replicates only inside living host cells", "biology")
F("vaccines", "function", "train the immune system to recognize and fight a specific pathogen", "biology")
F("antibiotics", "function", "kill or inhibit the growth of bacteria", "biology")
F("the lungs", "function", "exchange oxygen and carbon dioxide between the air and the blood", "biology")
F("the kidneys", "function", "filter waste products from the blood and regulate fluid balance", "biology")
F("the liver", "function", "processes nutrients, detoxifies chemicals, and produces bile", "biology")
F("the brain", "function", "controls thought, memory, emotion, movement, and involuntary body functions", "biology")
F("taxonomy", "definition", "the science of naming, describing, and classifying organisms", "biology")
F("Carl Linnaeus", "contribution", "established binomial nomenclature for naming species", "biology")
F("the biosphere", "definition", "the zone of Earth where life exists", "biology")
F("an ecosystem", "definition", "a community of living organisms interacting with their non-living environment", "biology")
F("producers", "role in an ecosystem", "make their own food through photosynthesis", "biology")
F("decomposers", "role in an ecosystem", "break down dead organisms and recycle nutrients", "biology")
F("the water cycle", "stages", "evaporation, condensation, precipitation, and collection", "earth science")
F("the rock cycle", "rock types", "igneous, sedimentary, and metamorphic", "earth science")
F("Earth's atmosphere", "most abundant gas", "nitrogen", "earth science")
F("the ozone layer", "function", "absorbs most of the Sun's harmful ultraviolet radiation", "earth science")
F("tectonic plates", "definition", "large moving slabs of Earth's lithosphere", "earth science")
F("an earthquake", "cause", "the sudden release of energy along a fault in Earth's crust", "earth science")
F("a volcano", "cause", "the eruption of molten rock, ash, and gases from beneath Earth's surface", "earth science")
F("the greenhouse effect", "definition", "the trapping of heat in the atmosphere by greenhouse gases", "earth science")
F("the main greenhouse gases", "list", "carbon dioxide, methane, nitrous oxide, and water vapour", "earth science")
F("Earth's Moon", "effect on oceans", "causes the main tides", "earth science")
F("the Solar System", "number of planets", "eight", "astronomy")
F("the Sun", "composition", "mostly hydrogen and helium", "astronomy")
F("the Sun", "approximate age", "about 4.6 billion years", "astronomy")
F("Mercury", "position from the Sun", "first planet", "astronomy")
F("Venus", "position from the Sun", "second planet", "astronomy")
F("Earth", "position from the Sun", "third planet", "astronomy")
F("Mars", "position from the Sun", "fourth planet", "astronomy")
F("Jupiter", "position from the Sun", "fifth planet", "astronomy")
F("Jupiter", "largest planet in the Solar System", "yes", "astronomy")
F("Saturn", "position from the Sun", "sixth planet", "astronomy")
F("Uranus", "position from the Sun", "seventh planet", "astronomy")
F("Neptune", "position from the Sun", "eighth planet", "astronomy")
F("the Milky Way", "type of galaxy", "barred spiral galaxy", "astronomy")
F("a light-year", "definition", "the distance that light travels in one year", "astronomy")
F("a black hole", "definition", "a region of space where gravity is so strong that nothing, not even light, can escape", "astronomy")
F("a star", "energy source", "nuclear fusion in its core", "astronomy")
F("the Big Bang theory", "description", "the universe expanded from an extremely hot and dense state about 13.8 billion years ago", "astronomy")
F("a planet", "definition", "a large body that orbits a star, is nearly round, and has cleared its orbital neighbourhood", "astronomy")
F("a comet", "composition", "ice, dust, and rocky material", "astronomy")
F("meteorology", "definition", "the study of the atmosphere and weather processes", "earth science")

# ---------------- Psychology
_psych = [
    ("Wilhelm Wundt", "role in psychology", "founded the first experimental psychology laboratory in 1879"),
    ("William James", "role in psychology", "a leading founder of functionalism"),
    ("Edward Titchener", "role in psychology", "a leading proponent of structuralism"),
    ("Sigmund Freud", "role in psychology", "founded psychoanalysis"),
    ("John B. Watson", "role in psychology", "a founder of behaviorism"),
    ("B. F. Skinner", "role in psychology", "developed operant conditioning and radical behaviorism"),
    ("Ivan Pavlov", "contribution", "discovered classical conditioning through experiments with dogs"),
    ("Albert Bandura", "contribution", "developed social learning theory and the Bobo doll experiment"),
    ("Jean Piaget", "contribution", "developed a stage theory of cognitive development in children"),
    ("Lev Vygotsky", "contribution", "emphasized social interaction and the zone of proximal development in learning"),
    ("Erik Erikson", "contribution", "developed an eight-stage theory of psychosocial development"),
    ("Abraham Maslow", "contribution", "proposed a hierarchy of human needs"),
    ("Carl Rogers", "role in psychology", "a founder of humanistic psychology and person-centered therapy"),
    ("Hermann Ebbinghaus", "contribution", "studied memory and described the forgetting curve"),
    ("George Miller", "contribution", "proposed that short-term memory holds about seven plus or minus two items"),
    ("Alan Baddeley", "contribution", "developed the working memory model"),
    ("Leon Festinger", "contribution", "proposed the theory of cognitive dissonance"),
    ("Solomon Asch", "contribution", "demonstrated conformity in line-judgment experiments"),
    ("Stanley Milgram", "contribution", "studied obedience to authority in a controversial experiment"),
    ("Philip Zimbardo", "contribution", "led the Stanford prison experiment"),
    ("Walter Mischel", "contribution", "conducted the marshmallow delayed-gratification experiments"),
    ("John Bowlby", "contribution", "developed attachment theory"),
    ("Mary Ainsworth", "contribution", "developed the Strange Situation procedure for studying attachment"),
    ("classical conditioning", "definition", "learning in which a neutral stimulus becomes associated with a meaningful stimulus and elicits a learned response"),
    ("operant conditioning", "definition", "learning in which behavior is shaped by its consequences"),
    ("positive reinforcement", "definition", "adding a desirable stimulus to increase the likelihood of a behavior"),
    ("negative reinforcement", "definition", "removing an unpleasant stimulus to increase the likelihood of a behavior"),
    ("positive punishment", "definition", "adding an unpleasant stimulus to decrease the likelihood of a behavior"),
    ("negative punishment", "definition", "removing a desirable stimulus to decrease the likelihood of a behavior"),
    ("observational learning", "definition", "learning by watching the behavior and consequences of others"),
    ("sensory memory", "definition", "the brief storage of sensory information before it is processed further"),
    ("short-term memory", "approximate capacity", "about seven plus or minus two items"),
    ("short-term memory", "approximate duration", "about 20 to 30 seconds without rehearsal"),
    ("long-term memory", "definition", "the relatively permanent storage of information over long periods"),
    ("working memory", "definition", "a limited-capacity system that temporarily holds and manipulates information"),
    ("episodic memory", "definition", "memory for personally experienced events and their context"),
    ("semantic memory", "definition", "memory for facts and general knowledge about the world"),
    ("procedural memory", "definition", "memory for how to perform skills and actions"),
    ("confirmation bias", "definition", "the tendency to search for and interpret information in ways that support existing beliefs"),
    ("hindsight bias", "definition", "the tendency to see past events as having been more predictable than they were"),
    ("anchoring effect", "definition", "the tendency to rely too heavily on the first piece of information encountered"),
    ("availability heuristic", "definition", "judging the likelihood of events by how easily examples come to mind"),
    ("representativeness heuristic", "definition", "judging likelihood by how closely something resembles a prototype"),
    ("fundamental attribution error", "definition", "overemphasizing personality factors and underestimating situational factors when explaining others' behavior"),
    ("cognitive dissonance", "definition", "the mental discomfort experienced when holding conflicting beliefs or attitudes"),
    ("self-serving bias", "definition", "the tendency to attribute successes to oneself and failures to external factors"),
    ("bystander effect", "definition", "the finding that individuals are less likely to help when others are present"),
    ("stereotyping", "definition", "generalizing characteristics to all members of a group"),
    ("prejudice", "definition", "a negative or positive preconceived attitude toward a group and its members"),
    ("discrimination", "definition", "unjustified negative behavior toward members of a group"),
    ("the id", "role in Freud's theory", "operates on the pleasure principle and seeks immediate gratification"),
    ("the ego", "role in Freud's theory", "operates on the reality principle and mediates between id and superego"),
    ("the superego", "role in Freud's theory", "represents internalized moral standards and values"),
    ("the sensorimotor stage", "age range in Piaget's theory", "birth to about 2 years"),
    ("the preoperational stage", "age range in Piaget's theory", "about 2 to 7 years"),
    ("the concrete operational stage", "age range in Piaget's theory", "about 7 to 11 years"),
    ("the formal operational stage", "age range in Piaget's theory", "about 11 years and older"),
    ("the Big Five personality traits", "five factors", "openness, conscientiousness, extraversion, agreeableness, and neuroticism"),
    ("the average IQ score", "value", "100"),
    ("the standard deviation of IQ scores", "value", "15"),
    ("the DSM-5", "purpose", "provides standardized criteria for diagnosing mental disorders"),
    ("nature versus nurture", "debate", "the relative contributions of heredity and environment to behavior"),
    ("neuroplasticity", "definition", "the brain's ability to reorganize its connections and functions through experience"),
    ("a neuron", "function", "transmits electrical and chemical signals throughout the nervous system"),
    ("a synapse", "definition", "the junction across which a neuron communicates with another cell"),
    ("dopamine", "role", "involved in reward, motivation, and movement control"),
    ("serotonin", "role", "influences mood, sleep, appetite, and social behavior"),
    ("amygdala", "function", "processes emotional responses, especially fear and threat detection"),
    ("hippocampus", "function", "essential for forming new long-term declarative memories"),
    ("cerebral cortex", "function", "higher-order processing such as perception, thought, language, and decision making"),
]
for s, r, o in _psych:
    F(s, r, o, "psychology")

# ---------------- History
_hist = [
    ("the Agricultural Revolution", "approximate start", "about 10,000 BCE"),
    ("the invention of writing in Sumer", "approximate date", "about 3200 BCE"),
    ("the construction of the Great Pyramid of Giza", "approximate date", "about 2560 BCE"),
    ("Hammurabi's Code", "approximate date", "about 1754 BCE"),
    ("the founding of Rome", "traditional date", "753 BCE"),
    ("the birth of Confucius", "year", "551 BCE"),
    ("the birth of the Buddha", "traditional year", "563 BCE"),
    ("the conquests of Alexander the Great", "period", "334 to 323 BCE"),
    ("the assassination of Julius Caesar", "year", "44 BCE"),
    ("the beginning of the Roman Empire under Augustus", "year", "27 BCE"),
    ("the eruption of Mount Vesuvius that buried Pompeii", "year", "79 CE"),
    ("the completion of the Colosseum in Rome", "year", "80 CE"),
    ("the fall of the Western Roman Empire", "year", "476 CE"),
    ("the Hegira of Muhammad from Mecca to Medina", "year", "622 CE"),
    ("the Battle of Hastings", "year", "1066"),
    ("the signing of the Magna Carta", "year", "1215"),
    ("the beginning of the Black Death in Europe", "year", "1347"),
    ("the fall of Constantinople to the Ottoman Empire", "year", "1453"),
    ("Gutenberg's invention of the movable-type printing press in Europe", "approximate year", "1440"),
    ("Columbus's first voyage to the Americas", "year", "1492"),
    ("Vasco da Gama's first sea route from Europe to India", "year", "1498"),
    ("the start of the Protestant Reformation", "year", "1517"),
    ("Magellan's expedition beginning its circumnavigation of the globe", "year", "1519"),
    ("the founding of the Mughal Empire by Babur", "year", "1526"),
    ("the defeat of the Spanish Armada", "year", "1588"),
    ("the establishment of the Tokugawa shogunate in Japan", "year", "1603"),
    ("the Thirty Years' War", "period", "1618 to 1648"),
    ("the English Civil War", "period", "1642 to 1651"),
    ("the Glorious Revolution in England", "year", "1688"),
    ("the beginning of the Industrial Revolution in Britain", "approximate period", "the 1760s"),
    ("James Watt's improved steam engine", "patent year", "1769"),
    ("the American Declaration of Independence", "year", "1776"),
    ("the start of the French Revolution", "year", "1789"),
    ("the Haitian Revolution", "period", "1791 to 1804"),
    ("the Napoleonic Wars", "period", "1803 to 1815"),
    ("the Battle of Waterloo", "year", "1815"),
    ("the First Opium War", "period", "1839 to 1842"),
    ("the publication of the Communist Manifesto", "year", "1848"),
    ("the American Civil War", "period", "1861 to 1865"),
    ("the Meiji Restoration in Japan", "year", "1868"),
    ("Alexander Graham Bell's patent for the telephone", "year", "1876"),
    ("Thomas Edison's successful incandescent light bulb", "year", "1879"),
    ("the Berlin Conference that partitioned Africa", "period", "1884 to 1885"),
    ("the Wright brothers' first powered airplane flight", "year", "1903"),
    ("World War I", "period", "1914 to 1918"),
    ("the Russian Revolution", "year", "1917"),
    ("the Treaty of Versailles", "year", "1919"),
    ("the start of the Great Depression", "year", "1929"),
    ("World War II", "period", "1939 to 1945"),
    ("the attack on Pearl Harbor", "year", "1941"),
    ("the D-Day landings in Normandy", "year", "1944"),
    ("the atomic bombings of Hiroshima and Nagasaki", "year", "1945"),
    ("the founding of the United Nations", "year", "1945"),
    ("the independence of India", "year", "1947"),
    ("the establishment of the State of Israel", "year", "1948"),
    ("the founding of NATO", "year", "1949"),
    ("the founding of the People's Republic of China", "year", "1949"),
    ("the Korean War", "period", "1950 to 1953"),
    ("the Suez Crisis", "year", "1956"),
    ("the launch of Sputnik 1", "year", "1957"),
    ("the start of China's Great Leap Forward", "year", "1958"),
    ("the construction of the Berlin Wall", "year", "1961"),
    ("the Cuban Missile Crisis", "year", "1962"),
    ("the Apollo 11 Moon landing", "year", "1969"),
    ("the Vietnam War", "period", "1955 to 1975"),
    ("the Watergate scandal", "years", "1972 to 1974"),
    ("the first global oil crisis", "year", "1973"),
    ("the Iranian Revolution", "year", "1979"),
    ("the Soviet invasion of Afghanistan", "year", "1979"),
    ("the Chernobyl nuclear disaster", "year", "1986"),
    ("the fall of the Berlin Wall", "year", "1989"),
    ("the dissolution of the Soviet Union", "year", "1991"),
    ("the Gulf War", "period", "1990 to 1991"),
    ("the Maastricht Treaty establishing the European Union", "year", "1993"),
    ("the September 11 terrorist attacks", "year", "2001"),
    ("the Iraq War beginning", "year", "2003"),
    ("the global financial crisis", "year", "2008"),
    ("the Arab Spring", "year", "2011"),
    ("the Russian annexation of Crimea", "year", "2014"),
    ("the COVID-19 pandemic being declared", "year", "2020"),
]
for s, r, o in _hist:
    F(s, r, o, "history")

# ---------------- Geography
_capitals = [
    ("Afghanistan", "Kabul"), ("Albania", "Tirana"), ("Algeria", "Algiers"), ("Argentina", "Buenos Aires"),
    ("Australia", "Canberra"), ("Austria", "Vienna"), ("Bangladesh", "Dhaka"), ("Belgium", "Brussels"),
    ("Bolivia", "La Paz"), ("Brazil", "Brasilia"), ("Bulgaria", "Sofia"), ("Cambodia", "Phnom Penh"),
    ("Canada", "Ottawa"), ("Chile", "Santiago"), ("China", "Beijing"), ("Colombia", "Bogota"),
    ("Croatia", "Zagreb"), ("Cuba", "Havana"), ("Czech Republic", "Prague"), ("Denmark", "Copenhagen"),
    ("Ecuador", "Quito"), ("Egypt", "Cairo"), ("Ethiopia", "Addis Ababa"), ("Finland", "Helsinki"),
    ("France", "Paris"), ("Germany", "Berlin"), ("Ghana", "Accra"), ("Greece", "Athens"),
    ("Hungary", "Budapest"), ("Iceland", "Reykjavik"), ("India", "New Delhi"), ("Indonesia", "Jakarta"),
    ("Iran", "Tehran"), ("Iraq", "Baghdad"), ("Ireland", "Dublin"), ("Israel", "Jerusalem"),
    ("Italy", "Rome"), ("Japan", "Tokyo"), ("Jordan", "Amman"), ("Kazakhstan", "Astana"),
    ("Kenya", "Nairobi"), ("North Korea", "Pyongyang"), ("South Korea", "Seoul"), ("Kuwait", "Kuwait City"),
    ("Lebanon", "Beirut"), ("Libya", "Tripoli"), ("Malaysia", "Kuala Lumpur"), ("Mexico", "Mexico City"),
    ("Mongolia", "Ulaanbaatar"), ("Morocco", "Rabat"), ("Myanmar", "Naypyidaw"), ("Nepal", "Kathmandu"),
    ("Netherlands", "Amsterdam"), ("New Zealand", "Wellington"), ("Nigeria", "Abuja"), ("Norway", "Oslo"),
    ("Pakistan", "Islamabad"), ("Peru", "Lima"), ("Philippines", "Manila"), ("Poland", "Warsaw"),
    ("Portugal", "Lisbon"), ("Romania", "Bucharest"), ("Russia", "Moscow"), ("Saudi Arabia", "Riyadh"),
    ("Serbia", "Belgrade"), ("Singapore", "Singapore"), ("South Africa", "Pretoria"), ("Spain", "Madrid"),
    ("Sri Lanka", "Colombo"), ("Sudan", "Khartoum"), ("Sweden", "Stockholm"), ("Switzerland", "Bern"),
    ("Syria", "Damascus"), ("Thailand", "Bangkok"), ("Tunisia", "Tunis"), ("Turkey", "Ankara"),
    ("Uganda", "Kampala"), ("Ukraine", "Kyiv"), ("United Arab Emirates", "Abu Dhabi"),
    ("United Kingdom", "London"), ("United States", "Washington, D.C."), ("Uruguay", "Montevideo"),
    ("Uzbekistan", "Tashkent"), ("Venezuela", "Caracas"), ("Vietnam", "Hanoi"), ("Yemen", "Sanaa"),
    ("Zimbabwe", "Harare"), ("Zambia", "Lusaka"),
]
for c, cap in _capitals:
    F(c, "capital city", cap, "geography")
_geo = [
    ("Africa", "largest desert", "the Sahara Desert"),
    ("Asia", "largest country by area", "Russia"),
    ("Africa", "longest river", "the Nile"),
    ("South America", "longest river", "the Amazon"),
    ("the world", "largest ocean", "the Pacific Ocean"),
    ("the world", "smallest ocean", "the Arctic Ocean"),
    ("the world", "largest hot desert", "the Sahara Desert"),
    ("the world", "largest cold desert", "Antarctica"),
    ("the world", "highest mountain above sea level", "Mount Everest"),
    ("Mount Everest", "height above sea level", "8,849 metres"),
    ("the Andes", "title", "the longest continental mountain range in the world"),
    ("the Amazon rainforest", "title", "the largest tropical rainforest in the world"),
    ("Greenland", "title", "the largest island in the world"),
    ("Vatican City", "title", "the smallest sovereign state in the world by area and population"),
    ("Russia", "title", "the largest country in the world by area"),
    ("India", "title", "the most populous country in the world as of 2023"),
    ("the Mariana Trench", "title", "the deepest oceanic trench in the world"),
    ("the Dead Sea", "title", "the lowest land elevation on Earth"),
    ("the Pacific Ocean", "title", "the largest and deepest ocean on Earth"),
    ("the Nile", "approximate length", "about 6,650 kilometres"),
    ("the Amazon River", "approximate length", "about 6,400 kilometres"),
    ("the Panama Canal", "connection", "the Atlantic Ocean and the Pacific Ocean"),
    ("the Suez Canal", "connection", "the Mediterranean Sea and the Red Sea"),
    ("the Equator", "latitude", "0 degrees"),
    ("the Prime Meridian", "longitude", "0 degrees"),
    ("the Tropic of Cancer", "latitude", "about 23.5 degrees north"),
    ("the Tropic of Capricorn", "latitude", "about 23.5 degrees south"),
    ("the Arctic Circle", "latitude", "about 66.5 degrees north"),
    ("the Antarctic Circle", "latitude", "about 66.5 degrees south"),
    ("Mount Kilimanjaro", "location", "Tanzania"),
    ("the Grand Canyon", "location", "Arizona, United States"),
    ("the Great Barrier Reef", "location", "off the coast of Queensland, Australia"),
    ("the Great Lakes", "list", "Lake Superior, Lake Michigan, Lake Huron, Lake Erie, and Lake Ontario"),
    ("the Caspian Sea", "title", "the largest inland body of water in the world"),
    ("Lake Baikal", "title", "the deepest freshwater lake in the world"),
    ("the Ring of Fire", "location", "the basin of the Pacific Ocean"),
    ("the Himalayas", "location", "Asia"),
    ("the Alps", "location", "Europe"),
    ("the Rocky Mountains", "location", "North America"),
    ("the Urals", "boundary", "the conventional boundary between Europe and Asia"),
    ("the Sahara", "location", "North Africa"),
    ("the Gobi", "location", "northern China and southern Mongolia"),
    ("the Atacama", "location", "northern Chile"),
    ("the Nile Delta", "location", "northern Egypt"),
    ("the Fertile Crescent", "location", "the Middle East"),
    ("the Mediterranean Sea", "connection", "Europe, Africa, and Asia"),
    ("the Black Sea", "connection", "Europe and Asia"),
    ("the Baltic Sea", "location", "northern Europe"),
    ("the Caribbean Sea", "location", "between North and South America"),
    ("the Red Sea", "location", "between Africa and the Arabian Peninsula"),
    ("the Persian Gulf", "location", "between Iran and the Arabian Peninsula"),
    ("the Bay of Bengal", "location", "northeastern Indian Ocean"),
    ("the Gulf of Mexico", "location", "south of the United States and east of Mexico"),
    ("the Hudson River", "location", "New York, United States"),
    ("the Mississippi River", "location", "the central United States"),
    ("the Yangtze River", "location", "China"),
    ("the Danube River", "location", "central and southeastern Europe"),
    ("the Rhine River", "location", "western Europe"),
    ("the Volga River", "location", "Russia"),
    ("the Congo River", "location", "central Africa"),
    ("the Mekong River", "location", "Southeast Asia"),
    ("the Ganges River", "location", "India and Bangladesh"),
    ("the Indus River", "location", "South Asia"),
    ("the Euphrates River", "location", "Western Asia"),
    ("the Tigris River", "location", "Western Asia"),
    ("the Colorado River", "location", "the southwestern United States and northwestern Mexico"),
    ("the Rio Grande", "location", "between the United States and Mexico"),
    ("the Murray River", "location", "southeastern Australia"),
    ("the Zambezi River", "location", "southern Africa"),
    ("the Niger River", "location", "West Africa"),
    ("Europe", "number of countries", "about 44"),
    ("Africa", "number of countries", "54"),
    ("Asia", "number of countries", "about 48"),
    ("North America", "number of countries", "23"),
    ("South America", "number of countries", "12"),
    ("Oceania", "number of countries", "14"),
    ("Antarctica", "status", "a continent with no sovereign countries"),
    ("the Pacific Ocean", "approximate area", "about 165 million square kilometres"),
    ("the Atlantic Ocean", "approximate area", "about 106 million square kilometres"),
    ("the Indian Ocean", "approximate area", "about 70 million square kilometres"),
    ("the Southern Ocean", "approximate area", "about 20 million square kilometres"),
    ("the Arctic Ocean", "approximate area", "about 14 million square kilometres"),
]
for s, r, o in _geo:
    F(s, r, o, "geography")

# ---------------- Technology, economics, literature, civics
_misc = [
    ("the Internet", "definition", "a global network of interconnected computer networks that communicate using standardized protocols"),
    ("the World Wide Web", "inventor", "Tim Berners-Lee"),
    ("the TCP/IP protocol suite", "purpose", "enables reliable communication across interconnected computer networks"),
    ("a CPU", "function", "executes instructions and performs calculations in a computer"),
    ("RAM", "purpose", "provides fast temporary working memory for running programs"),
    ("an operating system", "function", "manages hardware resources and provides services for computer programs"),
    ("an algorithm", "definition", "a finite sequence of well-defined steps for solving a problem"),
    ("a variable", "definition", "a named storage location that holds a value in a program"),
    ("a function", "definition", "a reusable block of code that performs a specific task"),
    ("a loop", "definition", "a programming construct that repeats a block of code while a condition holds or for a set of items"),
    ("binary code", "definition", "a system that represents data using only the digits 0 and 1"),
    ("a byte", "value", "8 bits"),
    ("a kilobyte", "value", "1,024 bytes in binary convention"),
    ("a megabyte", "value", "1,024 kilobytes in binary convention"),
    ("a gigabyte", "value", "1,024 megabytes in binary convention"),
    ("a database", "definition", "an organized collection of structured data that can be easily accessed and managed"),
    ("encryption", "purpose", "protects information by converting it into a form that only authorized parties can read"),
    ("public-key cryptography", "definition", "a cryptographic system that uses a pair of public and private keys"),
    ("a neural network", "definition", "a computing system inspired by biological neurons that learns patterns from data"),
    ("machine learning", "definition", "a field of artificial intelligence in which systems learn from data without being explicitly programmed for every task"),
    ("supply and demand", "definition", "the relationship between the quantity of a good producers offer and the quantity consumers are willing to buy"),
    ("inflation", "definition", "a sustained increase in the general price level of goods and services"),
    ("GDP", "definition", "the total market value of all final goods and services produced within a country in a given period"),
    ("opportunity cost", "definition", "the value of the next best alternative forgone when making a choice"),
    ("a market economy", "definition", "an economic system in which prices and production are determined mainly by supply and demand"),
    ("a central bank", "function", "manages a country's money supply, interest rates, and financial stability"),
    ("compound interest", "formula", "principal times one plus the interest rate raised to the number of periods"),
    ("the tragedy of the commons", "definition", "the overuse of a shared resource by individuals acting in their own self-interest"),
    ("the Wealth of Nations", "author", "Adam Smith"),
    ("The Prince", "author", "Niccolo Machiavelli"),
    ("The Republic", "author", "Plato"),
    ("The Iliad", "author", "Homer"),
    ("The Odyssey", "author", "Homer"),
    ("Hamlet", "author", "William Shakespeare"),
    ("Romeo and Juliet", "author", "William Shakespeare"),
    ("Pride and Prejudice", "author", "Jane Austen"),
    ("War and Peace", "author", "Leo Tolstoy"),
    ("1984", "author", "George Orwell"),
    ("Animal Farm", "author", "George Orwell"),
    ("Don Quixote", "author", "Miguel de Cervantes"),
    ("Things Fall Apart", "author", "Chinua Achebe"),
    ("One Hundred Years of Solitude", "author", "Gabriel Garcia Marquez"),
    ("Moby-Dick", "author", "Herman Melville"),
    ("The Divine Comedy", "author", "Dante Alighieri"),
    ("the sonnet", "definition", "a 14-line poem with a fixed rhyme scheme"),
    ("a metaphor", "definition", "a figure of speech that directly compares two unlike things"),
    ("a simile", "definition", "a figure of speech that compares two things using like or as"),
    ("personification", "definition", "a figure of speech that gives human qualities to non-human things"),
    ("alliteration", "definition", "the repetition of initial consonant sounds in nearby words"),
    ("irony", "definition", "a contrast between expectation and reality"),
    ("democracy", "definition", "a system of government in which power is vested in the people"),
    ("a republic", "definition", "a form of government in which the country is considered a public matter and leaders are elected"),
    ("separation of powers", "definition", "the division of government responsibilities into distinct branches to prevent any one branch from exercising excessive power"),
    ("the rule of law", "definition", "the principle that all people and institutions are subject to and accountable under the law"),
    ("a constitution", "definition", "the fundamental principles and rules by which a state is governed"),
    ("the Universal Declaration of Human Rights", "adopted year", "1948"),
    ("the United Nations", "founded year", "1945"),
    ("the Geneva Conventions", "purpose", "establish international legal standards for humanitarian treatment in war"),
    ("the Paris Agreement", "purpose", "an international treaty to limit global warming by reducing greenhouse gas emissions"),
]
for s, r, o in _misc:
    F(s, r, o, "general knowledge")

# de-duplicate identical (subject, relation)
_seen = set()
_dedup = []
for f in FACTS:
    key = (f[0].lower(), f[1].lower())
    if key not in _seen:
        _seen.add(key)
        _dedup.append(f)
FACTS = _dedup

TRAIN_QTEMPLATES = [
    "What is the {rel} of {subj}?",
    "State the {rel} of {subj}.",
    "Tell me the {rel} of {subj}.",
    "Give the {rel} for {subj}.",
    "In {domain}, what is the {rel} of {subj}?",
    "Knowledge check: what is the {rel} of {subj}?",
    "For {subj}, what is the {rel}?",
    "{subj}: what is the {rel}?",
    "Identify the {rel} of {subj}.",
    "In one short answer, what is the {rel} of {subj}?",
    "From {domain}, recall the {rel} of {subj}.",
    "What {rel} is associated with {subj}?",
]
EVAL_QTEMPLATES = [
    "Recall the {rel} of {subj}.",
    "Consider {subj}: what is its {rel}?",
    "From your knowledge of {domain}, give the {rel} of {subj}.",
    "Answer briefly: what is the {rel} of {subj}?",
    "Which {rel} corresponds to {subj}?",
    "Using your world knowledge, state the {rel} of {subj}.",
]
ANSWER_STYLES = ["{a}", "Answer: {a}", "It is {a}.", "{a}.", "The answer is {a}."]


def fact_to_qa(fact, rng, eval_mode=False):
    subj, rel, obj, domain = fact
    temps = EVAL_QTEMPLATES if eval_mode else TRAIN_QTEMPLATES
    q = temps[int(rng.integers(0, len(temps)))].format(subj=subj, rel=rel, domain=domain)
    if eval_mode:
        ans = obj
    else:
        ans = ANSWER_STYLES[int(rng.integers(0, len(ANSWER_STYLES)))].format(a=obj)
    prompt = f"<|user|>\n{q}\n<|assistant|>\n"
    return prompt, ans, q, obj


def wrap_text(prompt, ans):
    return f"{prompt}{ans}<|end|>"


# ----------------------------------------------------------------- procedural problems
def _fmt(x):
    if isinstance(x, float):
        if abs(x - round(x)) < 1e-9:
            return str(int(round(x)))
        return f"{x:.2f}".rstrip("0").rstrip(".")
    return str(x)


def procedural_example(rng, kind=None):
    """Return (question, answer_string, explanation). All numeric answers are exact or rounded."""
    kinds = ["arith", "percent", "linear", "geometry", "stats", "unit", "force", "speed", "density",
             "ohm", "work", "power", "energy", "temp", "weight", "pressure", "probability", "ratio"]
    k = kind or kinds[int(rng.integers(0, len(kinds)))]
    if k == "arith":
        op = ["add", "sub", "mul", "div"][int(rng.integers(0, 4))]
        if op == "add":
            a, b = int(rng.integers(10, 9999)), int(rng.integers(10, 9999)); q = f"What is {a} + {b}?"; ans = a + b
            ex = f"Add {a} and {b}: {a} + {b} = {ans}."
        elif op == "sub":
            a = int(rng.integers(20, 9999)); b = int(rng.integers(1, a)); q = f"What is {a} - {b}?"; ans = a - b
            ex = f"Subtract {b} from {a}: {a} - {b} = {ans}."
        elif op == "mul":
            a, b = int(rng.integers(2, 99)), int(rng.integers(2, 99)); q = f"What is {a} * {b}?"; ans = a * b
            ex = f"Multiply {a} by {b}: {a} * {b} = {ans}."
        else:
            b = int(rng.integers(2, 25)); ans = int(rng.integers(2, 200)); a = b * ans
            q = f"What is {a} / {b}?"; ex = f"Divide {a} by {b}: {a} / {b} = {ans}."
    elif k == "percent":
        p = int(rng.choice([5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 80]))
        base = int(rng.integers(2, 200)) * 20
        ans = base * p // 100; q = f"What is {p}% of {base}?"
        ex = f"{p}% of {base} is {base} * {p} / 100 = {ans}."
    elif k == "linear":
        x = int(rng.integers(1, 30)); a = int(rng.integers(2, 12)); b = int(rng.integers(1, 50)); c = a * x + b
        q = f"Solve for x: {a}x + {b} = {c}."; ans = x
        ex = f"Subtract {b} from both sides: {a}x = {c - b}. Divide by {a}: x = {x}."
    elif k == "geometry":
        t = int(rng.integers(0, 4))
        if t == 0:
            w, h = int(rng.integers(2, 50)), int(rng.integers(2, 50)); q = f"A rectangle has length {w} and width {h}. What is its area?"; ans = w * h
            ex = f"Area = length * width = {w} * {h} = {ans}."
        elif t == 1:
            b, h = int(rng.integers(2, 40)) * 2, int(rng.integers(2, 40)); q = f"A triangle has base {b} and height {h}. What is its area?"; ans = b * h // 2
            ex = f"Area = 1/2 * base * height = 1/2 * {b} * {h} = {ans}."
        elif t == 2:
            s = int(rng.integers(2, 30)); q = f"A cube has side length {s}. What is its volume?"; ans = s ** 3
            ex = f"Volume = side cubed = {s}^3 = {ans}."
        else:
            r = int(rng.integers(2, 30)); q = f"A circle has radius {r}. What is its area, using pi = 3.14?"; ans = round(3.14 * r * r, 2)
            ex = f"Area = pi * r^2 = 3.14 * {r}^2 = {_fmt(ans)}."
    elif k == "stats":
        a, b, c = int(rng.integers(1, 50)), int(rng.integers(1, 50)), int(rng.integers(1, 50))
        rem = (a + b + c) % 3
        if rem: c += 3 - rem
        q = f"What is the average of {a}, {b}, and {c}?"; ans = (a + b + c) // 3
        ex = f"Sum = {a} + {b} + {c} = {a + b + c}. Average = {a + b + c} / 3 = {ans}."
    elif k == "unit":
        t = int(rng.integers(0, 5))
        if t == 0:
            km = int(rng.integers(2, 200)); q = f"How many metres are in {km} kilometres?"; ans = km * 1000; ex = f"1 km = 1000 m, so {km} * 1000 = {ans} m."
        elif t == 1:
            kg = int(rng.integers(2, 200)); q = f"How many grams are in {kg} kilograms?"; ans = kg * 1000; ex = f"1 kg = 1000 g, so {kg} * 1000 = {ans} g."
        elif t == 2:
            h = int(rng.integers(2, 72)); q = f"How many minutes are in {h} hours?"; ans = h * 60; ex = f"1 hour = 60 minutes, so {h} * 60 = {ans}."
        elif t == 3:
            m = int(rng.integers(2, 40)); q = f"How many centimetres are in {m} metres?"; ans = m * 100; ex = f"1 m = 100 cm, so {m} * 100 = {ans}."
        else:
            h = int(rng.integers(1, 12)); m = int(rng.integers(1, 59)); q = f"How many minutes are in {h} hours and {m} minutes?"; ans = h * 60 + m
            ex = f"{h} * 60 + {m} = {h * 60} + {m} = {ans}."
    elif k == "force":
        m = int(rng.integers(2, 80)); acc = int(rng.integers(2, 20)); q = f"A net force acts on a {m} kg object and gives it an acceleration of {acc} m/s^2. What is the net force in newtons?"; ans = m * acc
        ex = f"Newton's second law: F = m * a = {m} * {acc} = {ans} N."
    elif k == "speed":
        t = int(rng.integers(2, 20)); d = t * int(rng.integers(3, 90)); q = f"A car travels {d} metres in {t} seconds. What is its average speed in metres per second?"; ans = d // t
        ex = f"Speed = distance / time = {d} / {t} = {ans} m/s."
    elif k == "density":
        v = int(rng.integers(2, 40)); rho = int(rng.integers(2, 20)); m = v * rho; q = f"A substance has mass {m} grams and volume {v} cubic centimetres. What is its density in grams per cubic centimetre?"; ans = rho
        ex = f"Density = mass / volume = {m} / {v} = {rho} g/cm^3."
    elif k == "ohm":
        i = int(rng.integers(1, 20)); r = int(rng.integers(2, 50)); q = f"A resistor of {r} ohms carries a current of {i} amperes. What is the voltage across it in volts?"; ans = i * r
        ex = f"Ohm's law: V = I * R = {i} * {r} = {ans} V."
    elif k == "work":
        f = int(rng.integers(5, 200)); d = int(rng.integers(2, 50)); q = f"A constant force of {f} newtons moves an object {d} metres in the direction of the force. How much work is done in joules?"; ans = f * d
        ex = f"Work = force * displacement = {f} * {d} = {ans} J."
    elif k == "power":
        w = int(rng.integers(2, 40)); t = int(rng.integers(2, 20)); ans = w * t; q = f"A machine does {ans} joules of work in {t} seconds. What is its power in watts?"; ex = f"Power = work / time = {ans} / {t} = {w} W."
        ans = w
    elif k == "energy":
        m = int(rng.integers(1, 20)) * 2; v = int(rng.integers(2, 25)); ans = m * v * v // 2; q = f"What is the kinetic energy in joules of a {m} kg object moving at {v} m/s?"; ex = f"KE = 1/2 * m * v^2 = 0.5 * {m} * {v}^2 = {ans} J."
    elif k == "temp":
        c = int(rng.integers(-40, 120)); t = int(rng.integers(0, 2))
        if t == 0:
            q = f"Convert {c} degrees Celsius to kelvin. Use K = C + 273.15."; ans = round(c + 273.15, 2); ex = f"K = {c} + 273.15 = {_fmt(ans)} K."
        else:
            q = f"Convert {c} degrees Celsius to degrees Fahrenheit. Use F = 9/5 * C + 32."; ans = round(9 * c / 5 + 32, 2); ex = f"F = 9/5 * {c} + 32 = {_fmt(ans)} degrees Fahrenheit."
    elif k == "weight":
        m = int(rng.integers(2, 80)); g = 9.8; ans = round(m * g, 1); q = f"What is the weight in newtons of a {m} kg object on Earth? Use g = 9.8 m/s^2."; ex = f"Weight = m * g = {m} * 9.8 = {_fmt(ans)} N."
    elif k == "pressure":
        f = int(rng.integers(2, 50)) * 10; a = int(rng.integers(2, 10)); q = f"A force of {f} newtons acts uniformly on an area of {a} square metres. What is the pressure in pascals?"; ans = f // a
        ex = f"Pressure = force / area = {f} / {a} = {ans} Pa."
    elif k == "probability":
        total = int(rng.integers(5, 30)); good = int(rng.integers(1, total)); q = f"A bag has {total} equally likely balls, of which {good} are red. What is the probability of drawing a red ball as a fraction in lowest terms?"
        g = math.gcd(good, total); ans = f"{good // g}/{total // g}"; ex = f"Probability = favorable / total = {good}/{total} = {ans}."
    else:  # ratio
        a, b, k2 = int(rng.integers(2, 15)), int(rng.integers(2, 15)), int(rng.integers(2, 10)); q = f"If {a} pencils cost {a * k2} dollars, how much do {b} pencils cost at the same rate in dollars?"; ans = b * k2
        ex = f"Unit price = {a * k2} / {a} = {k2} dollars. Cost = {b} * {k2} = {ans} dollars."
    return q, _fmt(ans), ex, k


def make_procedural_text(rng, kind=None):
    q, a, ex, k = procedural_example(rng, kind)
    prompt = f"<|user|>\n{q}\n<|assistant|>\n"
    ans = f"{ex} Answer: {a}"
    return prompt, ans, q, a, ex, k


# ----------------------------------------------------------------- generation
def generate_freeze(tok, target_tokens, val_tokens=50_000, seed=5032, batch_examples=512,
                    max_frac=0.72, log_every=100_000, max_seconds=None):
    """Generate token arrays + metadata until target_tokens. Returns (train_ids, val_ids, meta)."""
    import time
    rng = np.random.default_rng(seed)
    t0 = time.time()
    val_tr, val_va, va_chunks = [], [], []
    # held-out-template validation set (same facts, unseen question templates)
    got_val = 0
    while got_val < val_tokens:
        texts = []
        for _ in range(batch_examples):
            if rng.random() < 0.72:
                fact = FACTS[int(rng.integers(0, len(FACTS)))]
                p, a, _, _ = fact_to_qa(fact, rng, eval_mode=True)
                texts.append(wrap_text(p, a))
            else:
                p, ans, _, _, _, _ = make_procedural_text(rng)
                texts.append(wrap_text(p, ans))
        encs = tok.encode_batch(texts, add_special_tokens=False)
        for enc in encs:
            arr = np.asarray(enc.ids + [1], dtype=np.uint16)
            take = min(len(arr), val_tokens - got_val)
            va_chunks.append(arr[:take]); got_val += take
            if got_val >= val_tokens:
                break
    val_ids = np.concatenate(va_chunks).astype(np.uint16)

    chunks, got = [], 0
    fact_n = proc_n = 0
    domain_counts = {d: 0 for d in sorted(set(f[3] for f in FACTS))}
    proc_counts = {}
    while got < target_tokens:
        texts = []
        kinds = []
        for _ in range(batch_examples):
            if rng.random() < max_frac:
                fact = FACTS[int(rng.integers(0, len(FACTS)))]
                p, a, _, _ = fact_to_qa(fact, rng, eval_mode=False)
                if rng.random() < 0.08:
                    texts.append(f"<|user|>\nWrite one factual sentence about {fact[0]}.\n<|assistant|>\nThe {fact[1]} of {fact[0]} is {fact[2]}.")
                else:
                    texts.append(wrap_text(p, a))
                kinds.append(("fact", fact[3]))
            else:
                p, ans, q, a, ex, k = make_procedural_text(rng)
                texts.append(wrap_text(p, ans)); kinds.append(("proc", k))
        encs = tok.encode_batch(texts, add_special_tokens=False)
        for enc, (typ, dom) in zip(encs, kinds):
            arr = np.asarray(enc.ids + [1], dtype=np.uint16)
            take = min(len(arr), target_tokens - got)
            chunks.append(arr[:take]); got += take
            if typ == "fact":
                fact_n += 1; domain_counts[dom] = domain_counts.get(dom, 0) + 1
            else:
                proc_n += 1; proc_counts[dom] = proc_counts.get(dom, 0) + 1
            if got >= target_tokens:
                break
        if got >= log_every * (len(chunks) // 4000 + 1) or got >= target_tokens:
            pass
        if (got // 5_000_000) != ((got - len(encs) * 50) // 5_000_000):
            print(f"  [freeze] {got/1e6:.1f}M tokens fact_ex={fact_n:,} proc_ex={proc_n:,} elapsed={time.time()-t0:.0f}s", flush=True)
        if max_seconds and time.time() - t0 > max_seconds:
            break
    ids = np.concatenate(chunks).astype(np.uint16)
    meta = {
        "target_tokens": int(target_tokens), "actual_tokens": int(len(ids)), "val_tokens": int(len(val_ids)),
        "facts_in_db": len(FACTS), "fact_examples": int(fact_n), "procedural_examples": int(proc_n),
        "fact_fraction": round(fact_n / max(1, fact_n + proc_n), 4),
        "domain_example_counts": domain_counts, "procedural_kind_counts": proc_counts,
        "domains": sorted(set(f[3] for f in FACTS)),
        "train_question_templates": TRAIN_QTEMPLATES, "eval_question_templates": EVAL_QTEMPLATES,
        "format": "<|user|>\\n{question}\\n<|assistant|>\\n{answer}<|end|>",
        "seed": seed, "elapsed_s": round(time.time() - t0, 1),
        "note": "Fully synthetic/curated local corpus: paraphrased factual QA over curated facts plus procedurally generated maths/physics problems. Not a scrape of Wikipedia."
    }
    return ids, val_ids, meta


if __name__ == "__main__":
    for f in FACTS[:5]:
        print(f)
    print("facts", len(FACTS))
