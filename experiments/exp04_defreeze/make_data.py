"""
Experiment 4 - Data preparation
================================
Creates two clean, FineWeb-style prose datasets and a real byte-level BPE
tokenizer trained on them:

  train_200   : exactly 200 tokens   (the only data the base model trains on)
  freeze_1400 : exactly 1400 tokens  (unseen by training; stored in Freeze as
                                      vectors, later defreezes parameter slices)

The text is original encyclopedic web-style prose (ASCII only, no markup).
Run:  python3 experiments/exp4_defreeze/make_data.py
"""
import os, json
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
os.makedirs(DATA, exist_ok=True)

# ---------------------------------------------------------------------------
# Raw prose. A = the 200-token training set topic (the water cycle).
# B = the 1400-token Freeze set topic (the history of the printing press).
# ---------------------------------------------------------------------------
TEXT_A = """Water is always moving between the ocean, the air and the land. This movement is called the water cycle. Heat from the sun turns water on the surface of lakes and seas into vapor. The vapor rises into the sky and cools, and tiny drops of water gather into clouds. When the drops become heavy they fall as rain, snow or hail. Some of the water runs downhill into streams and rivers and returns to the sea. Some of it sinks into the ground and is stored there for a long time. Plants take up water through their roots and release it through their leaves. In this way the same water is used again and again, and the supply on Earth never runs out. Ice and snow on high mountains also store water. In spring the melting snow feeds the rivers below, so people who live far from the coast can still use fresh water all year."""

TEXT_B = """Before the printing press was invented, books were copied by hand. Scribes, often living in monasteries, spent months copying a single volume with a pen and ink. A mistake made on one page could ruin the work of many weeks. Because copying was so slow and costly, only a small number of people could own a book, and most libraries held only a few dozen volumes. Every copy was different, and many ancient texts survived only because someone took the trouble to write them out again and again.

In the middle of the fifteenth century, a goldsmith from Mainz in Germany named Johannes Gutenberg began to build a new kind of machine. His idea was simple but powerful. Instead of carving a whole page on a single wooden block, he cast each letter on its own small piece of metal. The pieces could be arranged in any order, inked, pressed onto paper, and then taken apart and used again for a completely different page. Gutenberg also developed a thick oil based ink that stuck to the metal letters, and he adapted the screw press that wine makers had used for centuries. By the 1450s his workshop was producing printed books, and the most famous of them was a beautiful edition of the Bible.

The work of a printer was slow and careful. A craftsman called a type founder melted a mixture of lead, tin and antimony and poured it into a small mold. The result was a tiny block with a single letter standing in relief on the top. A compositor then picked these pieces out of a tray and set them into a frame, line by line and letter by letter, reading the text backwards. When a whole page was ready, it was locked tight, inked with a pair of leather balls, covered with a sheet of slightly damp paper and rolled under the press. After the ink had dried, the sheets were hung up and later folded and sewn into a book.

The effects of this invention spread far beyond the workshop. Books became much cheaper, and within a few decades a reader in a growing city could buy a small printed book for the price of a few meals. Schools, universities and private readers suddenly had access to many more titles. Pamphlets, notices and news sheets could be printed quickly, and ideas began to travel across cities and kingdoms faster than ever before. Scientists shared their results in printed journals, so that a discovery made in one country could be tested and repeated in another. Many historians believe that the printing press helped to shape the Reformation, the rise of modern science and the growth of democratic debate.

The new craft spread quickly across Europe. A press was working in Rome before the end of the fifteenth century, and another was set up in Venice, which soon became a major center of publishing. In England, William Caxton brought a press to London in the 1470s and printed the first dated book in the country. Printers designed new letter shapes to please their customers, including the elegant sloping letters that we now call italics. They also began to number the pages and to add title pages, tables of contents and indexes, so that a printed book was easier to use than a handwritten one.

For several hundred years the basic parts of the press stayed much the same, but the machines grew larger and faster. In the early nineteenth century a steam powered press was built in London that could print thousands of sheets in an hour. Later, rotary presses printed on a continuous roll of paper instead of single sheets, and machines that set type automatically replaced the slow work of the compositor. Cheap newspapers and popular magazines appeared, and reading became a daily habit for millions of ordinary people.

In the twentieth century offset printing, which transfers ink from a plate to a rubber blanket and then to paper, made colour printing fast and inexpensive. By the end of the century computers had replaced metal type altogether, and digital presses could print a single copy of a book on demand. Yet the basic idea that Gutenberg brought to life remains unchanged. A page of text is still built from small movable pieces, and the same pieces can be rearranged to print almost anything, from a tiny label to a huge newspaper. The printing press turned knowledge into something that could be copied, carried and shared by everyone."""

# ---------------------------------------------------------------------------
# 1. Train a real byte-level BPE tokenizer on the combined clean corpus.
# ---------------------------------------------------------------------------
VOCAB_SIZE = 640
SPECIALS = ["<PAD>"]

tok = Tokenizer(models.BPE(unk_token=None))
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()
trainer = trainers.BpeTrainer(
    vocab_size=VOCAB_SIZE,
    special_tokens=SPECIALS,
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    show_progress=False,
)
tok.train_from_iterator([TEXT_A, TEXT_B], trainer)
tok_path = os.path.join(DATA, "tokenizer.json")
tok.save(tok_path)
V_actual = tok.get_vocab_size()
print(f"Tokenizer trained: vocab_size={V_actual} (requested {VOCAB_SIZE}), specials={SPECIALS}")
print(f"Saved: {tok_path}")

# ---------------------------------------------------------------------------
# 2. Slice the token streams to exactly 200 and 1400 tokens.
# ---------------------------------------------------------------------------
ids_a_raw = tok.encode(TEXT_A).ids
ids_b_raw = tok.encode(TEXT_B).ids
print(f"Raw encodes: A={len(ids_a_raw)} tokens, B={len(ids_b_raw)} tokens")
assert len(ids_a_raw) >= 200, f"TEXT_A too short: {len(ids_a_raw)} tokens < 200"
assert len(ids_b_raw) >= 1400, f"TEXT_B too short: {len(ids_b_raw)} tokens < 1400"

ids_a = ids_a_raw[:200]
ids_b = ids_b_raw[:1400]


def save_ds(name, ids, source_text, notes):
    text = tok.decode(ids, skip_special_tokens=False)
    rec = {
        "name": name,
        "n_tokens": len(ids),
        "token_ids": ids,
        "text": text,
        "notes": notes,
    }
    p = os.path.join(DATA, name + ".json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1)
    with open(os.path.join(DATA, name + ".txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(text + "\n")
    print(f"Saved {p}  ({len(ids)} tokens, {len(text)} chars)")
    return rec


rec_a = save_ds(
    "train_200", ids_a, TEXT_A,
    "Training data. Clean web-style prose. Base model trains on this ONLY.")
rec_b = save_ds(
    "freeze_1400", ids_b, TEXT_B,
    "Freeze data. Unseen during training. Encoded to vectors by the trained model, indexed in Freeze, later defreezes expert slices.")

print("\n--- train_200 first 180 chars decoded ---")
print(repr(rec_a["text"][:180]))
print("--- freeze_1400 first 180 chars decoded ---")
print(repr(rec_b["text"][:180]))
print("--- freeze_1400 last 120 chars decoded ---")
print(repr(rec_b["text"][-120:]))
print("\nDONE")
