import numpy as np
import matplotlib.pyplot as plt

from decimal import Decimal, getcontext

from toy_workflow.parameters import DECIMAL_PRECISION, EMBEDDING_PRECISION, l_EMBEDDING_DIM, DFR_LAMBDA, \
    PLAINTEXT_MODULUS

getcontext().prec = DECIMAL_PRECISION

"""
Helper functions for probability distributions
"""
def pmf_product(p, Xi_p, q, Xi_q):
    xmin, xmax = Xi_p.min(), Xi_p.max()
    ymin, ymax = Xi_q.min(), Xi_q.max()
    candidates = [
        xmin * ymin,
        xmin * ymax,
        xmax * ymin,
        xmax * ymax
    ]
    zmin = int(min(candidates))
    zmax = int(max(candidates))
    r = [Decimal(0)] * (zmax + 1 - zmin)
    Xi_r = np.arange(zmin, zmax + 1)
    for i, xi in enumerate(Xi_p):
        for j, xj in enumerate(Xi_q):
            r[int(xi) * int(xj) - zmin] += p[i] * q[j]
    return Xi_r, np.array(r)


def convolve_pmfs(pmf1, Xi_1, pmf2, Xi_2):
    pmf_conv = np.convolve(pmf1, pmf2)
    support_conv = np.arange(Xi_1[0] + Xi_2[0], Xi_1[-1] + Xi_2[-1] + 1)
    return support_conv, pmf_conv


def plot_pmf(pmf, Xi):
    import matplotlib.pyplot as plt
    plt.bar(Xi, pmf)
    plt.xlabel("Outcome")
    plt.ylabel("Probability")
    plt.title("PMF")
    plt.show()


"""
# Distribution of Plaintext coefficients

This function calculates the distribution of the coefficients after the performed operations (multiplications of the 
query embedding with the database). This determines the choice of the size of the plaintext module, guaranteeing that 
no overflow in the plaintext space happens, when retrieving the search score. 
"""
def plaintext_distribution(plot=True):

    # distribution of hte mebedding coefficients
    PMF_emb_coeff = np.array([Decimal(1) / Decimal(2**EMBEDDING_PRECISION) for _ in range(2**EMBEDDING_PRECISION)])
    Xi_emb_coeff = np.arange(-2**(EMBEDDING_PRECISION-1), 2**(EMBEDDING_PRECISION-1))
    if plot:
        plot_pmf(PMF_emb_coeff, Xi_emb_coeff)

    # ditribution of product of two coefficients
    Xi_coeff_prod, PMF_coeff_prod = pmf_product(PMF_emb_coeff, Xi_emb_coeff, PMF_emb_coeff, Xi_emb_coeff)
    assert(sum(PMF_coeff_prod) == 1)
    if plot:
        plot_pmf(PMF_coeff_prod, Xi_coeff_prod)

    # distribution of the sum of l products of coefficients
    PMF_poly_sum = PMF_coeff_prod
    Xi_poly_sum = Xi_coeff_prod
    print(f"convolution iterations (from {l_EMBEDDING_DIM-1} (embedding length = {l_EMBEDDING_DIM})): ", end="")
    for i in range(l_EMBEDDING_DIM-1):
        print(f"{i+1} ", end="")
        Xi_poly_sum, PMF_poly_sum = convolve_pmfs(PMF_poly_sum, Xi_poly_sum, PMF_coeff_prod, Xi_coeff_prod)
    print("")
    if plot:
        plot_pmf(PMF_poly_sum, Xi_poly_sum)
    return Xi_poly_sum, PMF_poly_sum


"""
This function is given a probability threshold **-DFR_LAMBDA** and will return the bounds on the plaintext space, that 
will not be exceeded during the scoring calculation with a probability of 1 - 2**(-DFR_LAMBDA). I.e this is 2**(-40).
The return value is the plaintext module.
"""
def get_probabilistic_pt_bound(scores_pmf, scores_x, log=False):
    threshold = Decimal(1) - Decimal(2) ** Decimal(-DFR_LAMBDA)

    center_idx = np.where(scores_x == 0)[0][0]
    left_tail = scores_pmf[:center_idx][::-1]
    left_cumsum = np.cumsum(left_tail)
    #print(left_cumsum[-1])

    right_tail = scores_pmf[center_idx + 1:]
    right_cumsum = np.cumsum(right_tail)
    #print(right_cumsum[-1])
    #print(left_cumsum[-1] + right_cumsum[-1] + scores_pmf[center_idx])
    #print(sum(scores_pmf))

    T = 0
    center_mass = scores_pmf[center_idx]
    if log:
        print(f"T={T}")
        print(f"center_mass = {center_mass} >?= {threshold}")
    loop = True
    if center_mass >= threshold:
        loop = False
    while loop:
        T += 1
        left_mass = left_cumsum[T-1] if T < len(left_tail) else left_cumsum[-1]
        right_mass = right_cumsum[T-1] if T < len(right_tail) else right_cumsum[-1]
        if log:
            print(f"T={T}")
            print(f"center_mass + left_mass + right_mass = {center_mass + left_mass + right_mass} >?= {threshold}")
        if center_mass + left_mass + right_mass > threshold:
            break
    print(f'The probability, that the score s reaches a value s <= {-T} or s >= {T} is < 2**{-DFR_LAMBDA} = \
{Decimal(2) ** Decimal(-DFR_LAMBDA)}.')
    return 2*T + 1  # plus 1 because of the value 0


"""
This function compares the coefficients of simulated coefficients with the theoretically calculated distribution to 
confirm its correctness.
We plot the ditribution, and the difference between the empiric and theoretic distribution, as well, as give quntitative
measures.
"""
def verify_plaintext_distribution(coefficients, pmf, pmf_x):

    fig, ax = plt.subplots()

    ####### First Plot - PMF ##########
    # ---- Overlay theoretical PMF ----
    if pmf is not None and pmf_x is not None:
        pmf = np.asarray(pmf, dtype=float)
        ax.plot(
            pmf_x,
            pmf,
            color=('black', 0.5),
            linewidth=1,
            label='Theoretical PMF'
        )

    # ---- Histogram of samples (empirical) ----
    min_coeff = np.min(coefficients)
    max_coeff = np.max(coefficients)
    num_bins = max_coeff-min_coeff
    counts, bins, _ = ax.hist(
        coefficients,
        bins=num_bins,
        align = 'left',
        edgecolor=None,
        alpha=0.6,
        label='Simulation samples',
        density=True
    )
    print("Sum of all histogram bins:", sum(counts))
    print("Number of coefficient samples:", len(coefficients))

    # ---- Plaintext Bounds  ----
    pt_bound_left = -PLAINTEXT_MODULUS // 2
    pt_bound_right = PLAINTEXT_MODULUS // 2 - 1
    worst_case_pt_bound = ((2 ** (EMBEDDING_PRECISION - 1)) ** 2 * l_EMBEDDING_DIM * 2) // 2
    wc_pt_bound_left = -worst_case_pt_bound
    wc_pt_bound_right = worst_case_pt_bound

    ax.axvline(pt_bound_left,  color='red',   linestyle='-',  linewidth=2, label='Plaintext bounds')
    ax.axvline(pt_bound_right, color='red',   linestyle='-',  linewidth=2)
    ax.axvline(wc_pt_bound_left,   color='green', linestyle='--', linewidth=2, label='Worst-case bounds')
    ax.axvline(wc_pt_bound_right,   color='green', linestyle='--', linewidth=2)

    # ---- Labels ----
    ax.set_xlabel('Value')
    ax.set_ylabel('Count')
    ax.set_title('Empirical vs. Theoretical Plaintext Distribution')
    ax.legend()

    ######## Second Plot - Difference of Distributions ########

    # calculate difference between distributions
    x_emp = bins[:-1]  # because bins marks the interval borders, thus has one value more than counts
    pmf_interp = np.interp(x_emp, pmf_x, pmf)
    diff = counts - pmf_interp

    def KL(a, b):
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)

        return np.sum(np.where(a != 0, a * np.log(a / b), 0))

    tv = 0.5 * np.sum(np.abs(diff))
    l1 = np.sum(diff)
    l2 = np.sqrt(np.sum(diff ** 2))
    linf = np.max(np.abs(diff))
    kl_div = KL(counts, pmf_interp)

    stats_text = (
        f"Total variation: {tv:.3e}\n"
        f"L1 error:        {l1:.3e}\n"
        f"L2 error:        {l2:.3e}\n"
        f"L∞ error:        {linf:.3e}\n"
        f"KL divergence:  {kl_div:.3e}\n"
        f"Samples:        {len(coefficients)}"
    )
    print(stats_text)

    fig2, ax2 = plt.subplots(figsize=(10, 3))
    ax2.axhline(0.0, color='black', linewidth=1)
    ax2.bar(
        x_emp,
        diff,
        width=1.0,
        color='red',
        alpha=0.6
    )
    ax2.text(
        0.99, 0.95,  # top-right corner
        stats_text,
        transform=ax2.transAxes,  # relative coordinates
        fontsize=10,
        verticalalignment='top',
        horizontalalignment='right',
        bbox=dict(
            boxstyle='round',
            facecolor='white',
            alpha=0.8
        )
    )
    ax2.set_xlabel('Value')
    ax2.set_ylabel('Emp − Theo')
    ax2.set_title('Difference (Empirical − Theoretical PMF)')
    ax2.grid(alpha=0.3)

    fig3, ax3 = plt.subplots(figsize=(10, 3))
    eps = 2 ** -300
    abs_diff = np.maximum(np.abs(diff), eps)

    ax3.bar(
        x_emp,
        abs_diff,
        width=1.0,
        alpha=0.7
    )

    ax3.set_yscale('log', base=2)
    ax3.set_xlabel('Value')
    ax3.set_ylabel('|Emp − Theo| (log₂)')
    ax3.set_title('Absolute Difference (log₂ scale)')
    ax3.grid(alpha=0.3, which='both')
    ax3.text(
        0.99, 0.95,  # top-right corner
        stats_text,
        transform=ax2.transAxes,  # relative coordinates
        fontsize=10,
        verticalalignment='top',
        horizontalalignment='right',
        bbox=dict(
            boxstyle='round',
            facecolor='white',
            alpha=0.8
        )
    )
    ax3.legend()

    plt.show()


def verify_error_distribution_samples_against_gaussian(samples, stdev):

    fig, ax = plt.subplots()

    # ---- Histogram of samples (empirical) ----
    min_coeff = np.min(samples)
    max_coeff = np.max(samples)

    bins = np.arange(min_coeff, max_coeff + 2)

    counts, bin_edges, _ = ax.hist(
        samples,
        bins=bins,
        align='left',
        alpha=0.6,
        label='Simulation samples',
        density=True
    )

    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    print("Sum of all histogram bins:", np.sum(counts))
    print("Number of coefficient samples:", len(samples))

    # ---- Gaussian with given standard deviation ----
    sigma = stdev
    mu = 0.0  # LWE error usually centered

    from scipy.stats import norm
    gaussian_pdf = norm.pdf(bin_centers, mu, sigma)

    ax.plot(
        bin_centers,
        gaussian_pdf,
        color='blue',
        linestyle='--',
        linewidth=2,
        label=f'Gaussian PDF (σ={sigma})'
    )

    # ---- Distribution comparison metrics ----
    eps = 1e-12  # numerical stability

    # Normalize explicitly (important!)
    empirical = counts / np.sum(counts)
    gaussian = gaussian_pdf / np.sum(gaussian_pdf)

    # KL divergence: D(empirical || gaussian)
    kl_div = np.sum(empirical * np.log((empirical + eps) / (gaussian + eps)))

    # L1 distance
    l1_dist = np.sum(np.abs(empirical - gaussian))

    # L2 distance
    l2_dist = np.sqrt(np.sum((empirical - gaussian) ** 2))

    print("Distribution comparison:")
    print(f"  KL divergence      : {kl_div:.6e}")
    print(f"  L1 distance        : {l1_dist:.6e}")
    print(f"  L2 distance        : {l2_dist:.6e}")

    # ---- Labels ----
    ax.set_xlabel('Value')
    ax.set_ylabel('Probability Density')
    ax.set_title('Empirical vs. Gaussian vs. Theoretical LWE Error Distribution')
    ax.legend()

    plt.show()



def verify_error_distribution_against_samples(samples, Xi, PMF):
    fig, ax = plt.subplots()

    ####### First Plot - PMF ##########
    # ---- Overlay theoretical PMF ----
    if PMF is not None and Xi is not None:
        pmf = np.asarray(PMF, dtype=float)
        ax.plot(
            Xi,
            pmf,
            color=('black', 0.5),
            linewidth=1,
            label='Theoretical PMF'
        )

    # ---- Histogram of samples (empirical) ----
    min_coeff = np.min(samples)
    max_coeff = np.max(samples)

    bins = np.arange(min_coeff, max_coeff + 2)

    counts, bins, _ = ax.hist(
        samples,
        bins=bins,
        align='left',
        edgecolor=None,
        alpha=0.6,
        label='Simulation samples',
        density=True
    )
    print("Sum of all histogram bins:", sum(counts))
    print("Number of coefficient samples:", len(samples))

    """# ---- Plaintext Bounds  ----
    pt_bound_left = -PLAINTEXT_MODULUS // 2
    pt_bound_right = PLAINTEXT_MODULUS // 2 - 1
    worst_case_pt_bound = ((2 ** (EMBEDDING_PRECISION - 1)) ** 2 * l_EMBEDDING_DIM * 2) // 2
    wc_pt_bound_left = -worst_case_pt_bound
    wc_pt_bound_right = worst_case_pt_bound

    ax.axvline(pt_bound_left, color='red', linestyle='-', linewidth=2, label='Plaintext bounds')
    ax.axvline(pt_bound_right, color='red', linestyle='-', linewidth=2)
    ax.axvline(wc_pt_bound_left, color='green', linestyle='--', linewidth=2, label='Worst-case bounds')
    ax.axvline(wc_pt_bound_right, color='green', linestyle='--', linewidth=2)
    """

    # ---- Labels ----
    ax.set_xlabel('Value')
    ax.set_ylabel('Count')
    ax.set_title('Empirical vs. Theoretical LWE Error Distribution')
    ax.legend()

    ######## Second Plot - Difference of Distributions ########
    if Xi is not None and PMF is not None:
        # calculate difference between distributions
        x_emp = bins[:-1]  # because bins marks the interval borders, thus has one value more than counts
        #pmf_interp = np.interp(x_emp, Xi, PMF)
        # Build exact lookup table
        pmf_dict = {int(x): float(p) for x, p in zip(Xi, PMF)}

        pmf_interp = np.array([
            pmf_dict.get(int(x), 0.0) for x in x_emp
        ], dtype=float)

        diff = counts - pmf_interp

        def KL(a, b):
            a = np.asarray(a, dtype=float)
            b = np.asarray(b, dtype=float)

            return np.sum(np.where(a != 0, a * np.log(a / b), 0))

        tv = 0.5 * np.sum(np.abs(diff))
        l1 = np.sum(diff)
        l2 = np.sqrt(np.sum(diff ** 2))
        linf = np.max(np.abs(diff))
        kl_div = KL(counts, pmf_interp)

        stats_text = (
            f"Total variation: {tv:.3e}\n"
            f"L1 error:        {l1:.3e}\n"
            f"L2 error:        {l2:.3e}\n"
            f"L∞ error:        {linf:.3e}\n"
            f"KL divergence:  {kl_div:.3e}\n"
            f"Samples:        {len(samples)}"
        )
        print(stats_text)

        fig2, ax2 = plt.subplots(figsize=(10, 3))
        ax2.axhline(0.0, color='black', linewidth=1)
        ax2.bar(
            x_emp,
            diff,
            width=1.0,
            color='red',
            alpha=0.6
        )
        ax2.text(
            0.99, 0.95,  # top-right corner
            stats_text,
            transform=ax2.transAxes,  # relative coordinates
            fontsize=10,
            verticalalignment='top',
            horizontalalignment='right',
            bbox=dict(
                boxstyle='round',
                facecolor='white',
                alpha=0.8
            )
        )
        ax2.set_xlabel('Value')
        ax2.set_ylabel('Emp − Theo')
        ax2.set_title('Difference (Empirical − Theoretical PMF)')
        ax2.grid(alpha=0.3)

        fig3, ax3 = plt.subplots(figsize=(10, 3))
        eps = 2 ** -300
        abs_diff = np.maximum(np.abs(diff), eps)

        ax3.bar(
            x_emp,
            abs_diff,
            width=1.0,
            alpha=0.7
        )

        ax3.set_yscale('log', base=2)
        ax3.set_xlabel('Value')
        ax3.set_ylabel('|Emp − Theo| (log₂)')
        ax3.set_title('Absolute Difference (log₂ scale)')
        ax3.grid(alpha=0.3, which='both')
        ax3.text(
            0.99, 0.95,  # top-right corner
            stats_text,
            transform=ax2.transAxes,  # relative coordinates
            fontsize=10,
            verticalalignment='top',
            horizontalalignment='right',
            bbox=dict(
                boxstyle='round',
                facecolor='white',
                alpha=0.8
            )
        )
        ax3.legend()

    plt.show()


