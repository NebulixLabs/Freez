"""Data for Exp24: internal Freeze v5 (synthetic novel facts + known QA)."""
import random, re

INSTR = ' Answer with only the value.'
SYSTEM = 'You are a precise factual assistant. Answer questions concisely.'


def norm_text(s):
    s = str(s).lower()
    s = re.sub(r'[^a-z0-9.]+', ' ', s)
    return ' '.join(s.split())


def gold_match(resp, gold):
    g = norm_text(gold).split()
    r = norm_text(resp).split()
    if not g:
        return False
    for i in range(len(r) - len(g) + 1):
        if r[i:i + len(g)] == g:
            return True
    return False


def make_messages(question):
    return [{'role': 'system', 'content': SYSTEM},
            {'role': 'user', 'content': question + INSTR}]


DOMAINS = [
    dict(prefix='Zorblax', kind='compound', attrs=[
        ('melting point', ' in kelvin', lambda rng: str(rng.randint(120, 990))),
        ('density', ' in grams per cubic centimetre', lambda rng: f'{rng.randint(1, 12)}.{rng.randint(0, 9)}'),
        ('color', '', lambda rng: rng.choice(['amber', 'cobalt', 'ochre', 'jade', 'violet', 'crimson', 'ivory', 'slate'])),
        ('industrial use', '', lambda rng: rng.choice(['ceramics', 'catalysis', 'glassmaking', 'pigments', 'batteries', 'coatings', 'lubricants', 'sensors']))]),
    dict(prefix='Quenric', kind='star system', attrs=[
        ('distance', ' in light years', lambda rng: str(rng.randint(12, 890))),
        ('number of planets', '', lambda rng: str(rng.randint(2, 14))),
        ('primary color', '', lambda rng: rng.choice(['pale blue', 'deep orange', 'bright gold', 'soft green', 'dull red', 'silver', 'violet', 'white'])),
        ('constellation', '', lambda rng: rng.choice(['Velorum', 'Orphion', 'Draconis', 'Caelum', 'Lyra Minor', 'Asterion', 'Cygnus', 'Vulpecula']))]),
    dict(prefix='Veltrix', kind='organism', attrs=[
        ('habitat', '', lambda rng: rng.choice(['vents', 'marshes', 'caves', 'reefs', 'dunes', 'canopy', 'tundra', 'estuaries'])),
        ('diet', '', lambda rng: rng.choice(['salts', 'spores', 'insects', 'algae', 'crustaceans', 'nectar', 'bark', 'fungi'])),
        ('lifespan', ' in years', lambda rng: str(rng.randint(2, 180))),
        ('body length', ' in centimetres', lambda rng: str(rng.randint(3, 95)))]),
    dict(prefix='Marnok', kind='treaty', attrs=[
        ('year', '', lambda rng: str(rng.randint(1400, 1990))),
        ('number of signatories', '', lambda rng: str(rng.randint(3, 24))),
        ('city', '', lambda rng: rng.choice(['Brannock', 'Telford', 'Marrowgate', 'Kestrel Bay', 'Dunhollow', 'Ashcross', 'Windmere', 'Oakhaven'])),
        ('subject', '', lambda rng: rng.choice(['trade', 'shipping', 'timber', 'borders', 'fishing', 'mining', 'grazing', 'water']))]),
    dict(prefix='Seldra', kind='protocol', attrs=[
        ('port', '', lambda rng: str(rng.randint(2000, 65000))),
        ('encoding', '', lambda rng: rng.choice(['ternary', 'varint', 'runlength', 'arithmetic', 'delta', 'binary', 'quaternary', 'mixed'])),
        ('year', '', lambda rng: str(rng.randint(1960, 2025))),
        ('author', '', lambda rng: rng.choice(['Halden', 'Ostrix', 'Verrick', 'Morn', 'Talsin', 'Bexley', 'Arden', 'Solvik']))]),
    dict(prefix='Thromble', kind='mineral', attrs=[
        ('hardness', '', lambda rng: f'{rng.randint(2, 9)}.{rng.randint(0, 9)}'),
        ('luster', '', lambda rng: rng.choice(['glassy', 'waxy', 'metallic', 'pearly', 'dull', 'silky', 'earthy', 'resinous'])),
        ('location', '', lambda rng: rng.choice(['ridge', 'cliffs', 'valley', 'flats', 'hills', 'basin', 'gorges', 'plateau'])),
        ('color', '', lambda rng: rng.choice(['rust', 'slate', 'ivory', 'moss', 'ink', 'smoke', 'umber', 'chalk']))]),
    dict(prefix='Palix', kind='therapy', attrs=[
        ('dose', ' in milligrams', lambda rng: str(rng.randint(5, 450))),
        ('target', '', lambda rng: rng.choice(['fever', 'inflammation', 'anemia', 'migraine', 'infection', 'posture', 'nausea', 'fatigue'])),
        ('trial size', ' in patients', lambda rng: str(rng.randint(40, 900))),
        ('route', '', lambda rng: rng.choice(['oral', 'topical', 'inhaled', 'injected', 'sublingual', 'nasal', 'dermal', 'rectal']))]),
    dict(prefix='Wexon', kind='language', attrs=[
        ('number of speakers', '', lambda rng: str(rng.randint(200, 90000))),
        ('region', '', lambda rng: rng.choice(['isles', 'plateau', 'delta', 'steppe', 'fjords', 'coast', 'desert', 'forest'])),
        ('family', '', lambda rng: rng.choice(['Ostric', 'Talenic', 'Vardic', 'Mirese', 'Kaldic', 'Surnic', 'Runic', 'Zeric'])),
        ('script', '', lambda rng: rng.choice(['runic', 'syllabic', 'cursive', 'pictographic', 'alphabetic', 'braille', 'glyphic', 'abjad']))]),
    # ---- Exp27: 8 additional disjoint fictional domains (16 slices total) ----
    dict(prefix='Cryonix', kind='alloy', attrs=[
        ('melting point', ' in kelvin', lambda rng: str(rng.randint(130, 940))),
        ('density', ' in grams per cubic centimetre', lambda rng: f'{rng.randint(2, 15)}.{rng.randint(0, 9)}'),
        ('surface color', '', lambda rng: rng.choice(['pewter', 'bronze', 'brass', 'charcoal', 'copper', 'chrome', 'gunmetal', 'rust'])),
        ('industrial use', '', lambda rng: rng.choice(['bearings', 'gears', 'valves', 'springs', 'housings', 'fasteners', 'bushings', 'nozzles']))]),
    dict(prefix='Lumirel', kind='beacon', attrs=[
        ('range', ' in nautical miles', lambda rng: str(rng.randint(6, 280))),
        ('signal code', '', lambda rng: rng.choice(['Aleph', 'Beryl', 'Cinder', 'Drift', 'Ember', 'Fathom', 'Glimmer', 'Haven'])),
        ('power source', '', lambda rng: rng.choice(['solar', 'tidal', 'geothermal', 'wind', 'battery', 'hydro', 'thermal', 'piezo'])),
        ('year installed', '', lambda rng: str(rng.randint(1850, 2020)))]),
    dict(prefix='Brennik', kind='engine', attrs=[
        ('displacement', ' in litres', lambda rng: f'{rng.randint(1, 12)}.{rng.randint(0, 9)}'),
        ('fuel', '', lambda rng: rng.choice(['diesel', 'hydrogen', 'electric', 'steam', 'methane', 'kerosene', 'propane', 'ammonia'])),
        ('origin city', '', lambda rng: rng.choice(['Dunfeld', 'Marrow', 'Kestrel', 'Bramwell', 'Tarn', 'Oakhurst', 'Larkin', 'Wrenfield'])),
        ('number of cylinders', '', lambda rng: str(rng.randint(2, 16)))]),
    dict(prefix='Sablev', kind='manuscript', attrs=[
        ('shelf mark', '', lambda rng: rng.choice(['Aurel', 'Bramble', 'Crown', 'Dusk', 'Elder', 'Fable', 'Garnet', 'Hollow'])),
        ('folios', '', lambda rng: str(rng.randint(12, 420))),
        ('language', '', lambda rng: rng.choice(['Old Vennic', 'High Tarn', 'Low Sable', 'Church Lothar', 'Vulgar Mire', 'East Wex', 'North Kald', 'Classical Orrin'])),
        ('century', '', lambda rng: str(rng.randint(8, 19)))]),
    dict(prefix='Orvath', kind='comet', attrs=[
        ('orbital period', ' in years', lambda rng: str(rng.randint(3, 880))),
        ('discovery year', '', lambda rng: str(rng.randint(1600, 2024))),
        ('tail color', '', lambda rng: rng.choice(['emerald', 'turquoise', 'magenta', 'gold', 'silver', 'indigo', 'rose', 'pearl'])),
        ('observatory', '', lambda rng: rng.choice(['Northhaven', 'Sable Hill', 'Larkspur', 'Dunmere', 'Greywatch', 'Mistfall', 'Ravenhold', 'Starwell']))]),
    dict(prefix='Tessaline', kind='polymer', attrs=[
        ('tensile strength', ' in megapascals', lambda rng: str(rng.randint(10, 520))),
        ('density', ' in grams per cubic centimetre', lambda rng: f'{rng.randint(1, 9)}.{rng.randint(0, 9)}'),
        ('color', '', lambda rng: rng.choice(['milky', 'smoky', 'clear', 'amber', 'chalk', 'obsidian', 'translucent', 'pearl'])),
        ('application', '', lambda rng: rng.choice(['packaging', 'insulation', 'adhesives', 'textiles', 'filters', 'sealants', 'films', 'coatings']))]),
    dict(prefix='Kardem', kind='fortress', attrs=[
        ('elevation', ' in metres', lambda rng: str(rng.randint(50, 3200))),
        ('wall thickness', ' in metres', lambda rng: f'{rng.randint(1, 9)}.{rng.randint(0, 9)}'),
        ('founding year', '', lambda rng: str(rng.randint(900, 1900))),
        ('region', '', lambda rng: rng.choice(['Vardan', 'Ostmark', 'Mirelands', 'Sundered Coast', 'High Wold', 'Thornwood', 'Grey Marches', 'Eastfold']))]),
    dict(prefix='Ulmara', kind='orchard', attrs=[
        ('yield', ' in tonnes', lambda rng: str(rng.randint(1, 90))),
        ('harvest month', '', lambda rng: rng.choice(['March', 'April', 'May', 'June', 'July', 'August', 'September', 'October'])),
        ('fruit variety', '', lambda rng: rng.choice(['Sable plum', 'Golden pear', 'Red quince', 'White peach', 'Pale apricot', 'Black cherry', 'Green fig', 'Wild medlar'])),
        ('irrigated by', '', lambda rng: rng.choice(['spring', 'canal', 'rainwater', 'well', 'river', 'tank', 'mist', 'aqueduct']))]),
]

# calibration-only fictional domains (never in the Freeze slices)
CAL_DOMAINS = [
    dict(prefix='Nexor', kind='instrument', attrs=[
        ('calibration code', '', lambda rng: rng.choice(['alpha', 'beta', 'gamma', 'delta', 'omega', 'sigma', 'theta', 'zeta'])),
        ('origin lab', '', lambda rng: rng.choice(['Kestrel', 'Marlow', 'Bexley', 'Talsin', 'Orrin', 'Halden', 'Verrick', 'Solvik'])),
        ('mass', ' in kilograms', lambda rng: str(rng.randint(2, 80))),
        ('year built', '', lambda rng: str(rng.randint(1950, 2020)))]),
    dict(prefix='Fyra', kind='festival', attrs=[
        ('founding year', '', lambda rng: str(rng.randint(1600, 2010))),
        ('host city', '', lambda rng: rng.choice(['Telford', 'Brannock', 'Marrowgate', 'Dunhollow', 'Ashcross', 'Windmere', 'Oakhaven', 'Kestrel Bay'])),
        ('duration', ' in days', lambda rng: str(rng.randint(1, 14))),
        ('theme', '', lambda rng: rng.choice(['harvest', 'lanterns', 'music', 'sailing', 'bloom', 'crafts', 'stars', 'rivers']))]),
]

TRAIN_TEMPLATES = [
    'What is the {attr} of {entity}, a {kind}{suffix}?',
    '{entity} is a {kind}. What is its {attr}{suffix}?',
    'For the {kind} {entity}, what is the {attr}{suffix}?',
    'State the {attr} of the {kind} named {entity}{suffix}.',
    'In one word, give the {attr} for {entity} ({kind}){suffix}.',
    'Answer this: what value is the {attr} of {entity}, which is a {kind}{suffix}?',
    'What {attr} does {entity} ({kind}) have{suffix}?',
    'What is the {attr}{suffix} for the {kind} {entity}?',
    'Complete the fact: {entity} ({kind}) - {attr}{suffix}: ____.',
    'Report the {attr}{suffix} of {entity}, which is classified as a {kind}.',
    'Give me the {attr}{suffix} for {entity} ({kind}).',
    '{entity}, a {kind}, has what {attr}{suffix}?',
]
EVAL_TEMPLATES = [
    'Tell me the {attr} of {entity}, the {kind}{suffix}.',
    'Consider {entity} ({kind}): what is its {attr}{suffix}?',
    'Identify the {attr} of {entity}, a {kind}{suffix}.',
    'Regarding {entity}, the {kind}: find its {attr}{suffix}.',
]


def gen_entity_facts(rng, domain, n_entities):
    out = []
    for i in range(n_entities):
        e = f"{domain['prefix']}-{i + 1:02d}"
        for attr, suffix, fn in domain['attrs']:
            out.append({'entity': e, 'kind': domain['kind'], 'attr': attr,
                        'suffix': suffix, 'value': fn(rng)})
    return out


def qa_from_fact(fact, template):
    q = template.format(attr=fact['attr'], entity=fact['entity'], kind=fact['kind'],
                        suffix=fact['suffix'])
    return q, fact['value']


def build_freeze_slices(n_slices, n_entities, n_eval_per_slice, seed=0):
    """Return slices: train QA (3 templates/fact), eval QA (held-out templates), facts, chunk texts."""
    rng = random.Random(seed + 777)
    slices = []
    for s in range(n_slices):
        dom = DOMAINS[s % len(DOMAINS)]
        facts = gen_entity_facts(rng, dom, n_entities)
        train = []
        chunks = []
        for fact in facts:
            for tpl in TRAIN_TEMPLATES:
                q, a = qa_from_fact(fact, tpl)
                train.append({'q': q, 'a': a})
            q0, a0 = qa_from_fact(fact, TRAIN_TEMPLATES[0])
            chunks.append(f"Q: {q0}{INSTR}\nA: {a0}")
        # eval: distinct facts sampled deterministically, held-out templates
        idxs = list(range(len(facts)))
        rng.shuffle(idxs)
        ev = []
        for j, fi in enumerate(idxs[:n_eval_per_slice]):
            q, a = qa_from_fact(facts[fi], EVAL_TEMPLATES[j % len(EVAL_TEMPLATES)])
            ev.append({'q': q, 'a': a, 'slice': s, 'entity': facts[fi]['entity'],
                       'attr': facts[fi]['attr']})
        slices.append({'slice': s, 'prefix': dom['prefix'], 'kind': dom['kind'],
                       'facts': facts, 'train': train, 'eval': ev, 'chunks': chunks})
    return slices


def build_cal_unknown(n_per_domain=20, seed=0):
    """Fictional calibration questions from separate unseen domains (for the gate)."""
    rng = random.Random(seed + 555)
    out = []
    for dom in CAL_DOMAINS:
        facts = gen_entity_facts(rng, dom, max(1, n_per_domain // len(dom['attrs'])))
        ev = []
        for j, fact in enumerate(facts[:n_per_domain]):
            q, a = qa_from_fact(fact, EVAL_TEMPLATES[j % len(EVAL_TEMPLATES)])
            ev.append({'q': q, 'a': a, 'slice': -1})
        out.extend(ev)
    return out


KNOWN_QA = [
    ('What is the capital of France?', 'Paris'), ('What is the capital of Japan?', 'Tokyo'),
    ('What is the capital of Italy?', 'Rome'), ('What is the capital of Germany?', 'Berlin'),
    ('What is the capital of Spain?', 'Madrid'), ('What is the capital of Egypt?', 'Cairo'),
    ('What is the capital of Canada?', 'Ottawa'), ('What is the capital of Australia?', 'Canberra'),
    ('What is the capital of Russia?', 'Moscow'), ('What is the capital of China?', 'Beijing'),
    ('What is the capital of Brazil?', 'Brasilia'), ('What is the capital of India?', 'New Delhi'),
    ('What planet is closest to the Sun?', 'Mercury'), ('Which planet is known as the Red Planet?', 'Mars'),
    ('What is the largest planet in the solar system?', 'Jupiter'),
    ('What is the chemical symbol for gold?', 'Au'), ('What is the chemical formula for water?', 'H2O'),
    ('What gas do humans need to breathe?', 'oxygen'), ('How many legs does a spider have?', '8'),
    ('How many legs does an insect have?', '6'), ('How many days are in a week?', '7'),
    ('How many days are in a leap year?', '366'), ('How many months are in a year?', '12'),
    ('How many continents are there on Earth?', '7'), ('How many bones are in the adult human body?', '206'),
    ('What is the boiling point of water in Celsius?', '100'), ('What is the freezing point of water in Celsius?', '0'),
    ('What is the chemical formula for table salt?', 'NaCl'), ('What is the largest ocean on Earth?', 'Pacific'),
    ('What is the longest river in Africa?', 'Nile'), ('What is the highest mountain in the world?', 'Everest'),
    ('Which organ pumps blood through the body?', 'heart'), ('What is the closest star to Earth?', 'Sun'),
    ('What is the hardest natural substance?', 'diamond'), ('What is 7 times 8?', '56'),
    ('What is 144 divided by 12?', '12'), ('What is the square root of 81?', '9'),
    ('What is 15 plus 27?', '42'), ('What is 100 minus 37?', '63'), ('What is 9 times 9?', '81'),
    ('What is the capital of Greece?', 'Athens'), ('What is the capital of Portugal?', 'Lisbon'),
    ('What is the capital of Sweden?', 'Stockholm'), ('What is the capital of Norway?', 'Oslo'),
    ('What is the capital of Poland?', 'Warsaw'), ('What is the capital of Turkey?', 'Ankara'),
    ('What is the capital of Mexico?', 'Mexico City'), ('What is the capital of Argentina?', 'Buenos Aires'),
    ('What is the capital of South Korea?', 'Seoul'), ('What is the capital of Thailand?', 'Bangkok'),
    ('In which year did World War II end?', '1945'), ('In which year did World War I begin?', '1914'),
    ('Who was the first President of the United States?', 'George Washington'),
    ('Who painted the Mona Lisa?', 'Leonardo da Vinci'), ('Who wrote Romeo and Juliet?', 'Shakespeare'),
    ('What language is spoken in Brazil?', 'Portuguese'), ('What is the currency of Japan?', 'yen'),
    ('What is the currency of the United Kingdom?', 'pound'), ('What is the largest desert in the world?', 'Antarctica'),
    ('What is the smallest country in the world?', 'Vatican City'), ('What is the main ingredient in guacamole?', 'avocado'),
    ('What is the chemical symbol for iron?', 'Fe'), ('What is the chemical symbol for sodium?', 'Na'),
    ('What is the powerhouse of the cell?', 'mitochondria'),
    ('What process do plants use to make food?', 'photosynthesis'),
    ('What is the freezing point of water in Fahrenheit?', '32'), ('What is the boiling point of water in Fahrenheit?', '212'),
    ('How many players are on a soccer team?', '11'), ('How many minutes are in an hour?', '60'),
    ('How many seconds are in a minute?', '60'), ('How many hours are in a day?', '24'),
    ('What is the capital of Switzerland?', 'Bern'), ('What is the capital of Austria?', 'Vienna'),
    ('What is the capital of Ireland?', 'Dublin'), ('What is the capital of Finland?', 'Helsinki'),
    ('What is the capital of Denmark?', 'Copenhagen'), ('What is the capital of Belgium?', 'Brussels'),
    ('What is the capital of the Netherlands?', 'Amsterdam'), ('What is the capital of Cuba?', 'Havana'),
    ('What is the capital of Chile?', 'Santiago'), ('What is the capital of Peru?', 'Lima'),
    ('What is the capital of Nigeria?', 'Abuja'), ('What is the capital of South Africa?', 'Pretoria'),
    ('What is 25 times 4?', '100'), ('What is 13 plus 29?', '42'),
    ('What is the square root of 144?', '12'), ('What is 1000 divided by 8?', '125'),
    ('What is the chemical symbol for oxygen?', 'O'), ('What is the chemical symbol for carbon?', 'C'),
    ('What is the chemical symbol for nitrogen?', 'N'), ('What is the largest mammal in the world?', 'blue whale'),
    ('What is the fastest land animal?', 'cheetah'), ('What is the tallest animal in the world?', 'giraffe'),
    ('What is the largest bird in the world?', 'ostrich'), ('What is the capital of Morocco?', 'Rabat'),
    ('What is the capital of Vietnam?', 'Hanoi'), ('What is the capital of Indonesia?', 'Jakarta'),
    ('What is the capital of the Philippines?', 'Manila'), ('What is the capital of Saudi Arabia?', 'Riyadh'),
    ('What is the capital of Iran?', 'Tehran'), ('What is the capital of Iraq?', 'Baghdad'),
    ('What is the capital of Pakistan?', 'Islamabad'), ('What is the capital of Bangladesh?', 'Dhaka'),
    ('What is the capital of Sri Lanka?', 'Colombo'),
]
