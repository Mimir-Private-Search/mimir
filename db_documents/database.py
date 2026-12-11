import csv
import math
import numpy as np

"""
Jede Datei wir in eine fixe Länge row_length kodiert. Das heißt für jede Datei, egal welcher Länge, wird ein fixer Block 
reserviert. Wenn die Datei kürzer ist, dann bleibt vieles in diesm Block frei. Falls die Datei länger ist wird 
sie abgeschnitten.

Nun wird die Database so konstruiert, dass, ja nachdem was der plaintext modulus p ist, jeweils mehrere Daten blöcke in
ein Database Z_p eintrag kodiert werden. Oder aber ein Datenblock auf meherer Database Z_p einträge gesplittet wird.

#TODO: Wie kann man die Blöcke pro Datei an die größe der Datei anpassen, sodass so wenig Platz wie möglich leer bleibt? 
"""


def load_data_from_csv(filename):
    """Read one sentence per line from a CSV file."""
    sentences = []
    with open(filename, newline='', encoding='utf-8') as csvfile:
        reader = csv.reader(csvfile)
        for row in reader:
            if len(row) > 0:
                sentences.append(row[0])
    return sentences


# -----------------------------
# Equivalent to Go's DBinfo
# -----------------------------
class DBinfo:
    def __init__(self, Num, row_length, P, Logq):
        self.Num = Num
        self.Row_length = row_length
        self.P = P
        self.Logq = Logq
        self.Packing = 0
        self.Ne = 0
        self.X = 0
        self.Basis = 0
        self.Squishing = 0
        self.Cols = 0

    def __str__(self):
        return (
            f"DBinfo(\n"
            f"  Num={self.Num},\n"
            f"  Row_length={self.Row_length},\n"
            f"  P={self.P},\n"
            f"  Logp={int(math.log2(self.P))},\n"
            f"  Logq={self.Logq},\n"
            f"  Packing={self.Packing},\n"
            f"  Ne=Number of Z_p elements={self.Ne},\n"
            f"  X={self.X},\n"
            f"  Basis={self.Basis},\n"
            f"  Squishing={self.Squishing},\n"
            f"  Cols={self.Cols}\n"
            f")"
        )


# -----------------------------
# Equivalent to Go's Matrix
# -----------------------------
class Matrix:
    def __init__(self, rows, cols):
        self.data = np.zeros((rows, cols), dtype=np.uint64)

    def set(self, val, row, col):
        self.data[row, col] = val

    def get(self, row, col):
        return int(self.data[row, col])

    def sub(self, val):
        self.data = (self.data - val).astype(np.int64)

    @property
    def shape(self):
        return self.data.shape


# -----------------------------
# Helper: base-p decomposition
# -----------------------------
def base_p(p, val, j):
    """Return j-th base-p digit of val"""
    return (val // (p ** j)) % p


def reconstruct_from_base_p(p, vals):
    """Reconstruct integer from base-p digits"""
    total = 0
    for i, v in enumerate(vals):
        total += v * (p ** i)
    return total


def approx_square_database_dims(Zp_elements, num_Zp_elements):
    l = int(math.floor(math.sqrt(Zp_elements)))
    print("l", l)
    # Ensure l divisible by ne
    rem = l % num_Zp_elements
    print("rem", rem)
    if rem != 0:
        l += num_Zp_elements - rem
    m = int(math.ceil(Zp_elements / l))
    return l, m


# -----------------------------
# Equivalent to Go's Database
# -----------------------------

def num_db_entries(N, row_length, P):
    """Return (db_entries, Ne, entries_per_elem) like Go's Num_DB_entries"""
    logp = int(math.log2(P))
    print("row length", row_length)
    if row_length <= logp:
        # Pack multiple DB entries into a single Z_p element
        entries_per_elem = logp // row_length
        db_entries = math.ceil(N / entries_per_elem)
        if db_entries == 0 or db_entries > N:
            raise ValueError(f"Num entries is {db_entries}; N is {N}")
        return db_entries, 1, entries_per_elem
    else:
        # Use multiple Z_p elements to represent a single DB entry
        ne = math.ceil(row_length / logp)  # equivalent to Compute_num_entries_base_p
        return N * ne, ne, 0


class Database:
    def __init__(self, Num, row_length, P, Logq):
        self.Info = DBinfo(Num, row_length, P, Logq)
        self.Data = None

    def make_db(self, vals):
        if len(vals) != self.Info.Num:
            raise ValueError("Bad input DB")

        # --- Compute number of DB entries, Ne, and entries_per_elem ---
        db_entries, Ne, entries_per_elem = num_db_entries(
            self.Info.Num, self.Info.Row_length, self.Info.P
        )

        self.Info.Ne = Ne
        self.Info.Packing = entries_per_elem
        self.Info.X = Ne
        self.Info.Basis = 0
        self.Info.Squishing = 0

        print(self.Info)

        # --- Compute matrix size (approx. square) ---
        l, m = approx_square_database_dims(db_entries, self.Info.Ne)
        required_slots = db_entries  # total number of Z_p elements we need
        if l * m < required_slots:
            l = required_slots
            m = 1

        print(f"Allocating matrix of shape ({l}, {m}) for {required_slots} Z_p elements")
        self.Data = Matrix(l, m)
        print("Matrix shape:", self.Data.shape)
        print("Used slots:", self.Info.Num * self.Info.Ne, "/", self.Data.shape[0] * self.Data.shape[1])

        # --- Fill matrix with base-p digits ---
        at = 0
        for i, elem in enumerate(vals):
            if self.Info.Packing > 0:
                # Pack multiple DB entries into a single Z_p element
                cur = 0
                coeff = 1
                for j in range(self.Info.Packing):
                    if i + j >= len(vals):
                        break
                    cur += vals[i + j] * coeff
                    coeff *= (1 << self.Info.Row_length)
                row = at // m
                col = at % m
                self.Data.set(cur, row, col)
                at += 1
            else:
                # Split single DB entry across Ne Z_p elements
                for j in range(self.Info.Ne):
                    row = at // m
                    col = at % m
                    self.Data.set(base_p(self.Info.P, elem, j), row, col)
                    at += 1

        # --- Map Z_p elements to [-p/2, p/2] ---
        self.Data.sub(self.Info.P // 2)

    def get_elem(self, i):
        if i >= self.Info.Num:
            raise IndexError("Index out of range")

        vals = []
        if self.Info.Packing > 0:
            # Reconstruct from packed Z_p element
            at = i // self.Info.Packing
            row = at // self.Data.shape[1]
            col = at % self.Data.shape[1]
            packed_val = self.Data.get(row, col) + self.Info.P // 2
            # Extract individual entries
            for j in range(self.Info.Packing):
                if i % self.Info.Packing == j:
                    vals.append((packed_val >> (self.Info.Row_length * j)) & ((1 << self.Info.Row_length) - 1))
        else:
            # Split entries
            for j in range(self.Info.Ne):
                at = i * self.Info.Ne + j
                row = at // self.Data.shape[1]
                col = at % self.Data.shape[1]
                val = (self.Data.get(row, col) + self.Info.P // 2) % self.Info.P
                vals.append(val)

        return reconstruct_from_base_p(self.Info.P, vals)


def encode_sentence_to_int(sentence, max_bytes=128):
    b = sentence.encode("utf-8")
    if len(b) > max_bytes:
        b = b[:max_bytes]
    else:
        b = b + bytes(max_bytes - len(b))
    return int.from_bytes(b, "little")


def decode_int_to_sentence(val, max_bytes=128):
    b = val.to_bytes(max_bytes, "little")
    return b.rstrip(b"\x00").decode("utf-8", errors="ignore")


# Encode all sentences to integers
filename = "../dataset.csv"
data = load_data_from_csv(filename)
vals = [encode_sentence_to_int(s, max_bytes=128) for s in data]
#vals = [encode_sentence_to_int(s, max_bytes=128) for s in ["I ", "I l"]]

# Define PIR parameters
P = 2 ** 64  # plaintext modulus
Logq = 50  # ciphertext modulus bits
row_length = 128 * 8  # bits per entry -> entry is limited to 128 characters
Num = len(vals)

for i, val in enumerate(vals):
    bits_needed = val.bit_length()
    elems_needed = math.ceil(bits_needed / math.log2(P))
    print(f"Sentence {i}: {bits_needed} bits, {elems_needed} Z_p elements")

# Build database
db = Database(Num, row_length, P, Logq)
db.make_db(vals)

print("Database shape:", db.Data.shape)
print("First entry reconstructed:", decode_int_to_sentence(db.get_elem(10)))
