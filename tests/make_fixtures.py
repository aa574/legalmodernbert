"""Build a synthetic case file and a tiny randomly-initialised ModernBERT so the
whole pipeline can be exercised offline on CPU. Not for real results.

    python tests/make_fixtures.py tests/_fixtures
"""
import json
import random
import sys
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
from transformers import ModernBertConfig, ModernBertForSequenceClassification, PreTrainedTokenizerFast

POS = ["the alibi was corroborated by two independent witnesses",
       "the Crown failed to establish identity beyond a reasonable doubt",
       "the search was found to breach section 8 of the Charter",
       "the DNA sample was mishandled and the chain of custody broken"]
NEG = ["the accused gave a voluntary confession after caution",
       "DNA evidence placed the accused at the scene",
       "the complainant's testimony was consistent and corroborated",
       "surveillance footage clearly identified the appellant"]
NEU = ["the trial judge failed to address one ground of appeal",
       "the evidence on the second count was mixed",
       "the record on sentencing was incomplete"]
FILLER = ["The matter was heard in Ottawa.", "Counsel made written submissions.",
          "The parties agreed on the chronology.", "Several exhibits were filed."]


def make_cases(n=90, seed=0):
    rnd = random.Random(seed)
    rows = []
    for i in range(n):
        lab = ["acquitted", "convicted", "new trial ordered"][i % 3]
        pool = {"acquitted": POS, "convicted": NEG, "new trial ordered": NEU}[lab]
        facts = " ".join(rnd.sample(FILLER, 3) + [f"It was argued that {rnd.choice(pool)}."])
        ev = f"The court noted that {rnd.choice(pool)}. " + rnd.choice(FILLER)
        rows.append({"id": f"case-{i}", "file_no": f"F{i // 2}", "facts": facts, "evidence": ev,
                     "reasoning": f"For these reasons the accused is {lab}.",  # must be excluded
                     "outcome": lab})
    return rows


def main(out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = make_cases()
    with open(out / "cases.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    corpus = [" ".join(str(v) for v in r.values()) for r in rows] * 5
    specials = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    tk = Tokenizer(models.BPE(unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tk.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=600, special_tokens=specials,
                           initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tk.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B [SEP]",
        special_tokens=[("[CLS]", tk.token_to_id("[CLS]")), ("[SEP]", tk.token_to_id("[SEP]"))])
    hf_tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="[PAD]", unk_token="[UNK]",
                                     cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]")
    model_dir = out / "tiny-modernbert"
    hf_tok.save_pretrained(model_dir)
    cfg = ModernBertConfig(vocab_size=len(hf_tok), hidden_size=64, intermediate_size=128,
                           num_hidden_layers=2, num_attention_heads=4, max_position_embeddings=512,
                           global_attn_every_n_layers=1, local_attention=64,
                           pad_token_id=hf_tok.pad_token_id, cls_token_id=hf_tok.cls_token_id,
                           sep_token_id=hf_tok.sep_token_id, bos_token_id=hf_tok.cls_token_id,
                           eos_token_id=hf_tok.sep_token_id, num_labels=3)
    ModernBertForSequenceClassification(cfg).save_pretrained(model_dir)
    print("fixtures written to", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "tests/_fixtures")
