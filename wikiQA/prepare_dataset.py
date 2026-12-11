"""
This file loads wanted the data from the WikiQA corpus and splits it into shards that could be distributed to different
machines.
"""

import csv
import os
import math
import sys

from wikiQA.parameters import DATASET_FILE, DATASET_NUM_DOCS, SHARD_OUTPUT_DIR, NUM_SHARDS, DATASET_LABEL


def load_WikiQA_dataset():
    # create output directory
    os.makedirs(SHARD_OUTPUT_DIR, exist_ok=True)

    shard_size = math.ceil(DATASET_NUM_DOCS / NUM_SHARDS)
    with open(DATASET_FILE, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")

        shard_index = 0
        current_count = 0

        shard_file = open(
            f"{SHARD_OUTPUT_DIR}/shard_{shard_index}.tsv",
            "w",
            encoding="utf-8",
            newline=""
        )
        writer = csv.writer(shard_file, delimiter="\t")

        # Write header
        writer.writerow(["SentenceID", "Sentence"])

        for row in reader:
            writer.writerow([row["SentenceID"], row["Sentence"]])
            current_count += 1

            if current_count >= shard_size:
                shard_file.close()
                shard_index += 1
                current_count = 0

                if shard_index >= NUM_SHARDS:
                    break

                shard_file = open(
                    f"{SHARD_OUTPUT_DIR}/shard_{shard_index}.tsv",
                    "w",
                    encoding="utf-8",
                    newline=""
                )
                writer = csv.writer(shard_file, delimiter="\t")
                writer.writerow(["SentenceID", "Sentence"])

        shard_file.close()

    print(f"Split dataset with {DATASET_NUM_DOCS} docs int {NUM_SHARDS} shards.")


def load_MSMarco_dataset():
    os.makedirs(SHARD_OUTPUT_DIR, exist_ok=True)

    shard_size = math.ceil(DATASET_NUM_DOCS / NUM_SHARDS)

    csv.field_size_limit(sys.maxsize)

    with open(DATASET_FILE, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")

        shard_index = 0
        current_count = 0

        shard_file = open(
            f"{SHARD_OUTPUT_DIR}/shard_{shard_index}.tsv",
            "w",
            encoding="utf-8",
            newline=""
        )
        writer = csv.writer(shard_file, delimiter="\t")

        # Header schreiben
        writer.writerow(["SentenceID", "Sentence", "SentenceURL"])

        for row in reader:
            # Sicherheit: überspringe kaputte Zeilen
            if len(row) < 4:
                continue

            sentence_id = row[0]
            sentence_url = row[1]
            sentence = row[3]

            writer.writerow([sentence_id, sentence, sentence_url])
            current_count += 1

            if current_count >= shard_size:
                shard_file.close()
                shard_index += 1
                current_count = 0

                if shard_index >= NUM_SHARDS:
                    break

                shard_file = open(
                    f"{SHARD_OUTPUT_DIR}/shard_{shard_index}.tsv",
                    "w",
                    encoding="utf-8",
                    newline=""
                )
                writer = csv.writer(shard_file, delimiter="\t")
                writer.writerow(["SentenceID", "Sentence", "SentenceURL"])

        shard_file.close()

    print(f"Split dataset with {DATASET_NUM_DOCS} docs into {NUM_SHARDS} shards.")


def prepare_dataset():
    if "WikiQA" in DATASET_LABEL:
        load_WikiQA_dataset()

    if "MSMarco" in DATASET_LABEL:
        load_MSMarco_dataset()

