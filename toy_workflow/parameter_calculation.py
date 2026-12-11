"""
This file contains the functions that have to be run to derive the correct parameters for the protocol.
For given parameters in parameters.py it calculates:
    - the plaintext modulus
"""
from toy_workflow.probability_distributions import plaintext_distribution, get_probabilistic_pt_bound

# calculate plaintext modulus
Xi_scores, PMF_scores = plaintext_distribution(plot=True)
pt_mod = get_probabilistic_pt_bound(PMF_scores, Xi_scores)
print("Set PLAINTEXT_MODULUS to ", pt_mod)

# TODO calulate the crypto parameters, such that we can use a pt_mod of PLAINTEXT_MODULUS ...