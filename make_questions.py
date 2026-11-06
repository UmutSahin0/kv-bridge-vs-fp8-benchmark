"""Test sorularini uretir -> testdata/questions.json

Her context uzun bir "samanlik" metni; icine birkac "igne" gizli:
  "The access code of the jade library is 4817."
Soru: "What is the access code of the jade library?"  -> dogru cevap 4817

Ayni context'e birden fazla soru sorulur (bridge_warm bunu kullanir).
Bir kez calistir; dort test scripti de ayni dosyayi okur.

  python make_questions.py
"""

import json
import random

from common import QUESTIONS

# yaklasik context uzunlugu (token) -> scriptler gercek sayiyi basar
LENGTHS = {"1K": 1000, "2K": 2000, "4K": 3800, "8K": 7300}
QUESTIONS_PER_CONTEXT = 5
SEED = 0
TOKENS_PER_SENTENCE = 18  # Qwen tokenizer'da dolgu cumlesi ~18 token

COLORS = ["amber", "cobalt", "crimson", "ivory", "jade", "onyx", "scarlet", "silver",
          "teal", "violet", "copper", "olive", "pearl", "indigo", "rust", "saffron"]
PLACES = ["harbor", "archive", "orchard", "foundry", "observatory", "granary", "library",
          "workshop", "lighthouse", "station", "vault", "garden", "quarry", "mill"]
CITIES = ["Ankara", "Lisbon", "Oslo", "Quito", "Hanoi", "Dakar", "Perth", "Tbilisi",
          "Riga", "Cusco", "Bergen", "Izmir", "Porto", "Nagoya"]
TOPICS = ["water usage", "shipping delays", "staff training", "solar panels", "inventory",
          "road repairs", "customer letters", "seed storage", "maintenance logs",
          "energy prices", "visitor numbers", "rainfall records"]
FILLER = [
    "In {year}, the regional office in {city} reviewed {n} reports about {topic}.",
    "A committee in {city} met {n} times to discuss {topic} and wrote a short summary.",
    "The {place} near {city} was repainted in {year}, and nobody complained about it.",
    "Volunteers counted {n} boxes related to {topic} during the spring inspection.",
    "Several notes about {topic} were moved to the {place} for safekeeping in {year}.",
    "Most staff in {city} agreed that {topic} needed more attention than last year.",
    "The old {place} kept a ledger with {n} pages, most of them about {topic}.",
    "By {year}, the team in {city} had replaced {n} lamps along the main corridor.",
]


def filler(rng: random.Random) -> str:
    return rng.choice(FILLER).format(
        year=rng.randint(1950, 2024), city=rng.choice(CITIES), n=rng.randint(3, 900),
        topic=rng.choice(TOPICS), place=rng.choice(PLACES))


def main() -> None:
    contexts = []
    for label, target in LENGTHS.items():
        rng = random.Random(f"{SEED}-{label}")
        names: set[str] = set()
        while len(names) < QUESTIONS_PER_CONTEXT:
            names.add(f"{rng.choice(COLORS)} {rng.choice(PLACES)}")
        facts = [(n, str(rng.randint(1000, 9999))) for n in sorted(names)]
        rng.shuffle(facts)

        sents = [filler(rng) for _ in range(target // TOKENS_PER_SENTENCE)]
        # igneleri metne esit araliklarla dagit (basta, ortada, sonda)
        for i, (name, code) in reversed(list(enumerate(facts))):
            pos = int((i + 0.5) / len(facts) * len(sents))
            sents.insert(pos, f"The access code of the {name} is {code}.")

        contexts.append({
            "id": label,
            "text": "Read the following document carefully. You will be asked a question about it.\n\n"
                    + " ".join(sents),
            "questions": [
                {"id": f"q{i}",
                 "question": f"\n\nQuestion: What is the access code of the {name}?\n"
                             "Answer with only the 4-digit code.\nAnswer:",
                 "expect": code}
                for i, (name, code) in enumerate(facts)
            ],
        })

    QUESTIONS.parent.mkdir(exist_ok=True)
    QUESTIONS.write_text(json.dumps({"contexts": contexts}, indent=2), encoding="utf-8")
    n = sum(len(c["questions"]) for c in contexts)
    print(f"{QUESTIONS}: {len(contexts)} context, {n} soru")
    for c in contexts:
        print(f"  {c['id']}: ~{LENGTHS[c['id']]} token, cevaplar {[q['expect'] for q in c['questions']]}")


if __name__ == "__main__":
    main()
