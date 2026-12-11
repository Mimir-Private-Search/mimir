from math import ceil, log, gcd, prod

# Calculation Parameters
DECIMAL_PRECISION = 50

# Database Parameters
B_BASE_DIGIT_KS = 2
B_BASE_DIGIT_PRIME = 2
C_NUM_CLUSTERS = 3
N_NUM_DOCS = C_NUM_CLUSTERS*4  # 24*24
DOCS_IN_CLUSTER = ceil(N_NUM_DOCS / C_NUM_CLUSTERS)
l_EMBEDDING_DIM = 8
EMBEDDING_PRECISION = 5
SMALLEST_EMBEDDING_ELEMENT_VALUE = -2**(EMBEDDING_PRECISION-1)
LARGEST_EMBEDDING_ELEMENT_VALUE = 2**(EMBEDDING_PRECISION-1)-1
DFR_LAMBDA = 40
CRT_PRIMES = [5,7,11,13]
SCORING_PLAINTEXT_MIN = 3335  # Run function get_probabilistic_pt_bound to get the needed modulus for the desired DFR
assert(prod(CRT_PRIMES) >= SCORING_PLAINTEXT_MIN)

# Search Parameters
NUM_SEARCH_RESULTS = min(1, DOCS_IN_CLUSTER)

# Crypto Parameters
LAMBDA = 128
LAMBDA_BYTES = int(128/8)
PLAINTEXT_MODULUS = 13  # This is used only for the tests in `cryptographic_protocol_steps`. For the full protocol the modules from CRT_INTS is used
n_LATTICE_DIMENSION = 4 # must be a power of 2
assert (int(log(n_LATTICE_DIMENSION, 2)) == log(n_LATTICE_DIMENSION, 2))  # n must be power of 2
q_CIPHERTEXT_MODULUS = 100000013
# assert(gcd(PLAINTEXT_MODULUS, q_CIPHERTEXT_MODULUS) == 1)
assert(gcd(n_LATTICE_DIMENSION, q_CIPHERTEXT_MODULUS)==1) # we need to multiply the ciphertexts with n^{-1} before/after the trace evaluation, so n needs to have an inverse mod p
Delta_ENCODING_FACTOR = q_CIPHERTEXT_MODULUS/PLAINTEXT_MODULUS
sigma_STANDARD_DEV = 2.0
SECRET_DISTRIBUTION = "ternary"
KS_DECOMP_BASE = 2
KS_DECOMP_LENGTH = ceil(log(q_CIPHERTEXT_MODULUS, KS_DECOMP_BASE))
RGSW_DECOMP_BASE = 2
RGSW_DECOMP_LENGTH = ceil(log(q_CIPHERTEXT_MODULUS, RGSW_DECOMP_BASE))


# Database Parameters
C_NUM_CLUSTERS = 3
N_NUM_DOCS = C_NUM_CLUSTERS*4*3  # 24*24
DOCS_IN_CLUSTER = ceil(N_NUM_DOCS / C_NUM_CLUSTERS)
s_CLUSTER_SPLITS = ceil(DOCS_IN_CLUSTER / n_LATTICE_DIMENSION)
DOCS_IN_CLUSTER_SPLIT = n_LATTICE_DIMENSION
l_EMBEDDING_DIM = 4
EMBEDDING_PRECISION = 5
SMALLEST_EMBEDDING_ELEMENT_VALUE = -2**(EMBEDDING_PRECISION-1)
LARGEST_EMBEDDING_ELEMENT_VALUE = 2**(EMBEDDING_PRECISION-1)-1
DFR_LAMBDA = 40
CRT_PRIMES = [5,7,11,13]
SCORING_PLAINTEXT_MIN = 3335  # Run function get_probabilistic_pt_bound to get the needed modulus for the desired DFR
assert(prod(CRT_PRIMES) >= SCORING_PLAINTEXT_MIN)


# Search Parameters
NUM_SEARCH_RESULTS = 1
assert(NUM_SEARCH_RESULTS <= DOCS_IN_CLUSTER)

# Embedding parameters
EMBEDDING_MODEL = "sentence-transformers/msmarco-distilbert-base-tas-b"
EMBEDDING_MODEL_SIZE = 265*2**20*8 # 265 MB is the size of the .bin file on the huggingface hub
EMBEDDING_DIMENSION = 768  # given by model
PCA_DIMENSION = 192

NUM_FINE_CLUSTERS = 100
