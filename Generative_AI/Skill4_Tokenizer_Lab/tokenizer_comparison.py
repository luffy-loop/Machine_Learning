
from tokenizers import Tokenizer
from tokenizers.models import BPE, WordPiece
from tokenizers.trainers import BpeTrainer, WordPieceTrainer
from tokenizers.pre_tokenizers import ByteLevel, BertPreTokenizer
from tokenizers.normalizers import BertNormalizer
import sentencepiece as spm
import pandas as pd


# 1. Multilingual sample dataset
sentences = {
    "English": [
        "Artificial Intelligence is transforming the world.",
        "Machine learning helps computers learn from data.",
        "Natural Language Processing enables computers to understand human language."
    ],
    "Telugu": [
        "కృత్రిమ మేధస్సు ప్రపంచాన్ని మారుస్తోంది.",
        "యంత్ర అభ్యాసం డేటా నుండి నేర్చుకోవడానికి సహాయపడుతుంది.",
        "సహజ భాషా ప్రాసెసింగ్ కంప్యూటర్లకు మానవ భాషను అర్థం చేసుకోవడానికి సహాయపడుతుంది."
    ],
    "Hindi": [
        "कृत्रिम बुद्धिमत्ता दुनिया को बदल रही है।",
        "मशीन लर्निंग कंप्यूटर को डेटा से सीखने में मदद करती है।",
        "प्राकृतिक भाषा प्रसंस्करण कंप्यूटर को मानव भाषा समझने में मदद करता है।"
    ]
}

all_sentences = [
    sentence
    for language_sentences in sentences.values()
    for sentence in language_sentences
]


# 2. Create a small training corpus
training_text = all_sentences * 20

with open("multilingual_corpus.txt", "w", encoding="utf-8") as file:
    for sentence in training_text:
        file.write(sentence + "\n")


# 3. Train byte-level BPE
bpe_tokenizer = Tokenizer(BPE(unk_token="[UNK]"))

byte_level = ByteLevel(add_prefix_space=False)
bpe_tokenizer.pre_tokenizer = byte_level

bpe_trainer = BpeTrainer(
    vocab_size=500,
    min_frequency=2,
    initial_alphabet=ByteLevel.alphabet(),
    special_tokens=["[UNK]", "[PAD]", "[CLS]", "[SEP]"]
)

bpe_tokenizer.train_from_iterator(
    training_text,
    trainer=bpe_trainer
)

bpe_tokenizer.save("bpe_tokenizer.json")


# 4. Train WordPiece
wordpiece_tokenizer = Tokenizer(
    WordPiece(unk_token="[UNK]")
)

wordpiece_tokenizer.normalizer = BertNormalizer()
wordpiece_tokenizer.pre_tokenizer = BertPreTokenizer()

wordpiece_trainer = WordPieceTrainer(
    vocab_size=500,
    min_frequency=2,
    special_tokens=[
        "[UNK]", "[PAD]", "[CLS]", "[SEP]", "[MASK]"
    ]
)

wordpiece_tokenizer.train_from_iterator(
    training_text,
    trainer=wordpiece_trainer
)

wordpiece_tokenizer.save("wordpiece_tokenizer.json")


# 5. Train SentencePiece using its BPE model
spm.SentencePieceTrainer.train(
    input="multilingual_corpus.txt",
    model_prefix="sentencepiece",
    vocab_size=500,
    model_type="bpe",
    character_coverage=1.0,
    hard_vocab_limit=False,
    shuffle_input_sentence=False
)

sentencepiece_tokenizer = spm.SentencePieceProcessor(
    model_file="sentencepiece.model"
)


# 6. Tokenize all test sentences and collect results
results = []

for language, language_sentences in sentences.items():
    for sentence in language_sentences:

        bpe_tokens = bpe_tokenizer.encode(sentence).tokens

        wordpiece_tokens = wordpiece_tokenizer.encode(
            sentence
        ).tokens

        sentencepiece_tokens = sentencepiece_tokenizer.encode(
            sentence,
            out_type=str
        )

        results.append({
            "Language": language,
            "Sentence": sentence,
            "BPE Count": len(bpe_tokens),
            "WordPiece Count": len(wordpiece_tokens),
            "SentencePiece Count": len(sentencepiece_tokens),
            "BPE Tokens": " ".join(bpe_tokens),
            "WordPiece Tokens": " ".join(wordpiece_tokens),
            "SentencePiece Tokens": " ".join(sentencepiece_tokens)
        })


# 7. Display detailed results
df = pd.DataFrame(results)

print("\nTOKENIZER COMPARISON - TOKEN COUNTS\n")

print(df[
    [
        "Language",
        "BPE Count",
        "WordPiece Count",
        "SentencePiece Count"
    ]
].to_string(index=False))


print("\nTOKEN BREAKDOWN\n")

for _, row in df.iterrows():
    print("\nLanguage:", row["Language"])
    print("Sentence:", row["Sentence"])
    print("BPE:", row["BPE Tokens"])
    print("WordPiece:", row["WordPiece Tokens"])
    print("SentencePiece:", row["SentencePiece Tokens"])


# 8. Average token count by language
print("\nAVERAGE TOKEN COUNT BY LANGUAGE\n")

summary = df.groupby("Language")[
    ["BPE Count", "WordPiece Count", "SentencePiece Count"]
].mean()

print(summary)


# 9. Save results
df.to_csv(
    "tokenizer_comparison_results.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nResults saved to tokenizer_comparison_results.csv")
