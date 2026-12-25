from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer
import os, sys

text_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "README.md")
text = open(text_path, encoding="utf-8", errors="ignore").read()
texts = [text * 40]
tok = Tokenizer(BPE())
tok.pre_tokenizer = ByteLevel()
tok.decoder = ByteLevelDecoder()
trainer = BpeTrainer(vocab_size=2048, special_tokens=["[PAD]", "[EOS]"],
                     initial_alphabet=ByteLevel.alphabet())
tok.train_from_iterator(texts, trainer=trainer)
out = sys.argv[1] if len(sys.argv) > 1 else "data_synth2/tokenizer.json"
tok.save(out)
print("vocab", tok.get_vocab_size(), "pad", tok.token_to_id("[PAD]"), "eos", tok.token_to_id("[EOS]"), "->", out)
